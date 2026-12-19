"""The disk-backed job runner: a job's true state survives the program that started it, two jobs for the same
thing cannot overlap, and a cancel stops the whole process tree."""
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from pipeline import jobs as jobs_module
from pipeline.jobs import JobBusy, JobManager

PY = sys.executable
SLEEP = [PY, "-c", "import time; print('started', flush=True); time.sleep(60)"]


def wait_for(condition, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.1)
    return False


class JobTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.manager = JobManager(self.dir)
        self.addCleanup(self._stop_everything)

    def _stop_everything(self):
        for job in JobManager(self.dir).list():
            if job.status == "running":
                JobManager(self.dir).cancel(job.id)

    def test_a_finished_job_reports_its_exit_code_and_output(self):
        ok = self.manager.wait(self.manager.start("says hi", [PY, "-c", "print('hi there')"], self.dir), timeout=30)
        self.assertEqual((ok.status, ok.returncode), ("ok", 0))
        self.assertIn("hi there", ok.tail())
        bad = self.manager.wait(self.manager.start("fails", [PY, "-c", "raise SystemExit(3)"], self.dir), timeout=30)
        self.assertEqual((bad.status, bad.returncode), ("failed", 3))
        self.assertIsNotNone(bad.finished_at)

    def test_a_command_that_cannot_start_is_a_failed_job_not_a_crash(self):
        job = self.manager.wait(self.manager.start("no such program", ["definitely-not-a-program-xyz"], self.dir), timeout=30)
        self.assertEqual((job.status, job.returncode), ("failed", 127))

    def test_another_manager_sees_the_same_jobs_with_their_true_state(self):
        # What a restarted dashboard (or the runner, or a second terminal) sees.
        done = self.manager.wait(self.manager.start("quick", [PY, "-c", "print(1)"], self.dir, kind="run", target="m"), timeout=30)
        running = self.manager.start("slow", SLEEP, self.dir)
        other = JobManager(self.dir)
        seen = {job.id: job for job in other.list()}
        self.assertEqual(seen[done.id].status, "ok")
        self.assertEqual((seen[done.id].kind, seen[done.id].target), ("run", "m"))
        self.assertEqual(seen[running.id].status, "running")
        self.assertEqual(other.list()[0].id, running.id)                 # newest first
        self.assertEqual(other.get(done.id).returncode, 0)
        self.assertIsNone(other.get("nope"))
        self.assertIsNone(other.get("../escape"))

    def test_a_second_job_for_the_same_lock_group_is_refused_while_the_first_runs(self):
        first = self.manager.start("train m", SLEEP, self.dir, lock_group="model:m")
        with self.assertRaises(JobBusy) as raised:
            JobManager(self.dir).start("train m again", SLEEP, self.dir, lock_group="model:m")
        self.assertEqual(raised.exception.job.id, first.id)
        # The group name is the real one ("model:<type>"); its lock is an ordinary file whatever the name holds.
        self.assertEqual(sorted(path.name for path in (self.dir / "locks").iterdir()), ["model_m.lock"])
        other = self.manager.start("train n", [PY, "-c", "pass"], self.dir, lock_group="model:n")      # another group is free
        self.manager.wait(other, timeout=30)
        self.manager.cancel(first.id)
        again = self.manager.start("train m again", [PY, "-c", "pass"], self.dir, lock_group="model:m")  # freed once it ended
        self.assertEqual(self.manager.wait(again, timeout=30).status, "ok")

    def test_cancel_stops_the_grandchild_too(self):
        # wrapper -> parent -> grandchild, like wrapper -> step runner -> trainer. The grandchild writes its pid.
        marker = self.dir / "grandchild.pid"
        grandchild = f"import os, time; open(r'{marker}', 'w').write(str(os.getpid())); time.sleep(120)"
        parent = f"import subprocess, sys; subprocess.call([sys.executable, '-c', {grandchild!r}])"
        job = self.manager.start("chain", [PY, "-c", parent], self.dir, lock_group="chain")
        self.assertTrue(wait_for(marker.is_file), "the grandchild never started")
        self.assertTrue(wait_for(lambda: marker.read_text().strip().isdigit()))
        pid = int(marker.read_text())
        self.assertTrue(jobs_module.pid_alive(pid))
        cancelled = JobManager(self.dir).cancel(job.id)                  # from another manager, as the dashboard would
        self.assertEqual(cancelled.status, "cancelled")
        self.assertTrue(wait_for(lambda: not jobs_module.pid_alive(pid)), "the grandchild survived the cancel")
        self.assertIsNone(self.manager.holder("chain"))
        self.assertEqual(self.manager.cancel(job.id).status, "cancelled")  # cancelling again changes nothing

    def test_a_job_whose_process_vanished_is_lost_not_running(self):
        job = self.manager.start("doomed", SLEEP, self.dir)
        self.assertTrue(wait_for(lambda: "started" in job.tail()))
        jobs_module.kill_tree(job.pid)                                   # killed behind the runner's back: no cancel marker
        self.assertTrue(wait_for(lambda: JobManager(self.dir).get(job.id).status == "lost"))

    def test_the_log_file_is_not_held_open_by_the_manager(self):
        job = self.manager.wait(self.manager.start("quick", [PY, "-c", "print('x')"], self.dir), timeout=30)
        job.log_path.rename(job.log_path.with_suffix(".moved"))          # fails on Windows if a handle is still open


if __name__ == "__main__":
    unittest.main()
