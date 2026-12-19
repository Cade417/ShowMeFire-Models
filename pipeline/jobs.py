"""Background-subprocess job runner whose state lives on disk.

Shared by `smf run`, the CLI data orchestrator (pipeline/run.py) and the dashboard (dashboard/app.py), so a
terminal command and a button do exactly the same thing: launch a script's own CLI as a subprocess, with its
own manifest/retry logic untouched, and capture its output to a log file.

Every job is three files under JOBS_DIR:
    <id>.json   the record (label, command, when, which lock it holds, the wrapper's pid)
    <id>.log    stdout + stderr
    <id>.exit   the exit code, written by pipeline/_exec.py when the command ends
plus <id>.cancel when someone asked for it to stop. Status is read from those files, never from a process
handle, so any program (a restarted dashboard, another terminal, the runner) sees the same jobs with the same
true state:

    running     no exit file, and the wrapper process is alive
    ok/failed   exit file says 0 / non-zero
    cancelled   a cancel was requested and the process is gone
    lost        no exit file, no cancel, and the process is gone (the machine restarted, or it was killed)

Two jobs that would write the same outputs must not overlap: `lock_group` names what a job holds (a model, a
data source), and starting a second job for a group whose holder is still running raises JobBusy.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths

JOBS_DIR = paths.REPORTS_DIR / "jobs"
EXEC_WRAPPER = Path(__file__).resolve().with_name("_exec.py")
FINISHED = ("ok", "failed", "cancelled", "lost")


class JobBusy(Exception):
    """Another job holding the same lock group is still running. `.job` is that job."""

    def __init__(self, job: "Job"):
        super().__init__(f"{job.label} is already running (job {job.id}, started {time.strftime('%H:%M', time.localtime(job.started_at))})")
        self.job = job


def pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))        # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259   # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def kill_tree(pid: int) -> None:
    """Stop a job's wrapper and everything it started. A multi-step chain is wrapper -> step runner -> the
    actual trainer, so ending only the first process would leave the trainer running."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        import signal
        try:
            os.killpg(int(pid), signal.SIGTERM)
        except OSError:
            pass


@dataclass
class Job:
    id: str
    label: str
    command: List[str]
    cwd: Path
    log_path: Path
    status: str = "running"  # running | ok | failed | cancelled | lost
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    returncode: Optional[int] = None
    kind: str = ""            # "run" (a model) or "data" (a data source); "" for an ad hoc command
    target: str = ""          # the model type or data source key
    lock_group: str = ""
    pid: Optional[int] = None
    process: Optional[subprocess.Popen] = field(default=None, repr=False)

    @property
    def record_path(self) -> Path:
        return self.log_path.with_suffix(".json")

    @property
    def exit_path(self) -> Path:
        return self.log_path.with_suffix(".exit")

    @property
    def cancel_path(self) -> Path:
        return self.log_path.with_suffix(".cancel")

    def refresh(self) -> "Job":
        if self.status != "running":
            return self
        if self.process is not None:
            self.process.poll()                    # reap it, so the pid check below sees it gone
        if self.exit_path.is_file():
            try:
                self.returncode = int(self.exit_path.read_text(encoding="utf-8").strip())
            except ValueError:
                self.returncode = 1
            self.status = "ok" if self.returncode == 0 else "failed"
            self.finished_at = self.exit_path.stat().st_mtime
        elif not pid_alive(self.pid):
            if self.exit_path.is_file():           # it finished between the two checks
                return self.refresh()
            cancelled = self.cancel_path.is_file()
            self.status = "cancelled" if cancelled else "lost"
            self.finished_at = self.cancel_path.stat().st_mtime if cancelled else (
                self.log_path.stat().st_mtime if self.log_path.is_file() else self.started_at)
        return self

    def tail(self, max_bytes: int = 20000) -> str:
        if not self.log_path.exists():
            return ""
        with open(self.log_path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - max_bytes))
            return handle.read().decode("utf-8", errors="replace")

    def as_dict(self) -> dict:
        self.refresh()
        return {
            "id": self.id, "label": self.label, "command": self.command,
            "status": self.status, "started_at": self.started_at,
            "finished_at": self.finished_at, "returncode": self.returncode,
            "log_path": str(self.log_path), "kind": self.kind, "target": self.target, "lock_group": self.lock_group,
        }


class JobManager:
    """Starts, lists and cancels jobs. Holds no state of its own: every instance, in any process, sees the
    same jobs, because they are files under `jobs_dir`."""

    def __init__(self, jobs_dir: Optional[Path] = None):
        self.jobs_dir = Path(jobs_dir or JOBS_DIR)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        (self.jobs_dir / "locks").mkdir(exist_ok=True)
        self._started: dict = {}                    # jobs this instance launched, kept for their process handle

    # --- reading ---

    def _load(self, record_path: Path) -> Optional[Job]:
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        job = Job(id=record["id"], label=record["label"], command=record["command"], cwd=Path(record["cwd"]),
                  log_path=record_path.with_suffix(".log"), started_at=record["started_at"], kind=record.get("kind", ""),
                  target=record.get("target", ""), lock_group=record.get("lock_group", ""), pid=record.get("pid"),
                  process=getattr(self._started.get(record["id"]), "process", None))
        return job.refresh()

    def get(self, job_id: str) -> Optional[Job]:
        path = self.jobs_dir / f"{job_id}.json"
        return self._load(path) if job_id.isalnum() and path.is_file() else None

    def list(self, limit: Optional[int] = None) -> List[Job]:
        """Newest first."""
        jobs = [job for job in (self._load(path) for path in self.jobs_dir.glob("*.json")) if job is not None]
        jobs.sort(key=lambda job: job.started_at, reverse=True)
        return jobs[:limit] if limit else jobs

    def _lock_path(self, lock_group: str) -> Path:
        # A group is a name like "model:fire_escape". A colon cannot be in a Windows file name (NTFS would quietly
        # write an alternate data stream of a file called "model"), so anything but letters, digits, - and _ becomes _.
        return self.jobs_dir / "locks" / ("".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in lock_group) + ".lock")

    def holder(self, lock_group: str) -> Optional[Job]:
        """The running job that holds `lock_group`, if any. A lock left by a finished job counts for nothing."""
        lock = self._lock_path(lock_group)
        try:
            job = self.get(lock.read_text(encoding="utf-8").strip())
        except OSError:
            return None
        return job if job is not None and job.status == "running" else None

    # --- acting ---

    def start(self, label: str, command: List[str], cwd: Path, *, kind: str = "", target: str = "",
              lock_group: str = "", job_id: Optional[str] = None) -> Job:
        with _start_lock(self.jobs_dir / ".start.lock"):
            if lock_group:
                busy = self.holder(lock_group)
                if busy is not None:
                    raise JobBusy(busy)
            job_id = job_id or uuid.uuid4().hex[:12]
            if not job_id.isalnum() or (self.jobs_dir / f"{job_id}.json").exists():
                raise ValueError("Invalid or duplicate job ID")
            log_path = self.jobs_dir / f"{job_id}.log"
            job = Job(id=job_id, label=label, command=list(command), cwd=Path(cwd), log_path=log_path, kind=kind,
                      target=target, lock_group=lock_group)
            wrapped = [sys.executable, str(EXEC_WRAPPER), str(job.exit_path), "--", *command]
            with open(log_path, "w", encoding="utf-8") as log_file:        # the child keeps its own copy of the handle
                job.process = subprocess.Popen(wrapped, cwd=str(cwd), stdout=log_file, stderr=subprocess.STDOUT,
                                               stdin=subprocess.DEVNULL, env=_subprocess_env(),
                                               **({} if os.name == "nt" else {"start_new_session": True}))
            job.pid = job.process.pid
            record = {"id": job.id, "label": label, "command": list(command), "cwd": str(cwd), "started_at": job.started_at,
                      "kind": kind, "target": target, "lock_group": lock_group, "pid": job.pid}
            temporary = job.record_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(record), encoding="utf-8")
            os.replace(temporary, job.record_path)
            if lock_group:
                self._lock_path(lock_group).write_text(job.id, encoding="utf-8")
            self._started[job.id] = job
            return job

    def cancel(self, job_id: str) -> Optional[Job]:
        """Stop a running job and everything it started. Returns the job (None if there is no such job)."""
        job = self.get(job_id)
        if job is None or job.status != "running":
            return job
        job.cancel_path.write_text(str(time.time()), encoding="utf-8")
        kill_tree(job.pid)
        for _ in range(50):                         # the kill is asynchronous; give it up to five seconds
            if not pid_alive(job.pid):
                break
            time.sleep(0.1)
        return self.get(job_id)

    def wait(self, job: Job, timeout: Optional[float] = None, poll: float = 0.2) -> Job:
        deadline = None if timeout is None else time.time() + timeout
        while job.refresh().status == "running" and (deadline is None or time.time() < deadline):
            time.sleep(poll)
        return job


@contextmanager
def _start_lock(path: Path):
    """Keep the group check and durable job registration in one critical section."""
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _subprocess_env():
    # Same fix documented in scripts/sync_training_data.py's _run(): a
    # non-interactive child process falls back to the ANSI codepage and
    # raises UnicodeEncodeError on any emoji/checkmark print (Herbie does
    # this on every fetch attempt) without these two set.
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    env.pop("SMF_RUNNER_TOKEN", None)
    return env
