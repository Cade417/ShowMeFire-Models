"""Report local training metadata and accept allowlisted training assignments over HTTPS."""
import json
import os
import re
import shutil
import sys
import time
from argparse import Namespace
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import paths
from pipeline import registry, status
from pipeline.jobs import JobBusy, JobManager
from smf import report
from smf.cli import run_command
from smf import transfer


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def redact(text):
    from dotenv import dotenv_values

    values = list(dotenv_values(paths.REPO_ROOT / ".env").values())
    values.extend(value for key, value in os.environ.items()
                  if re.search(r"TOKEN|SECRET|PASSWORD|CREDENTIAL|API_?KEY", key, re.I))
    values.append(str(paths.DATA_ROOT))
    values.append(os.path.expanduser("~"))
    for value in sorted({v for v in values if v and len(v) >= 4}, key=len, reverse=True):
        text = text.replace(value, "[redacted]")
        text = text.replace(value.replace("\\", "/"), "[redacted]")
        text = text.replace(json.dumps(value)[1:-1], "[redacted]")
    text = re.sub(r"(?i)\bBearer\s+[\w.+=/-]+", "Bearer [redacted]", text)
    return re.sub(r"(?i)\b([\w-]*(?:key|token|secret|password))\s*[:=]\s*\S+", r"\1=[redacted]", text)


def catalog(allowed):
    rows = []
    for target in registry.TRAIN_TARGETS:
        summary = report.summarize(target)
        rows.append({
            "key": target.model_type, "label": target.label,
            "stages": list(dict.fromkeys(step.stage for step in target.steps)),
            "remote": target.model_type in allowed and target.available(),
            "scorecard": {key: summary.get(key) for key in ("headline", "baselines", "overall_pass", "version")}
            if summary else None,
        })
    return rows


def start_assignment(manager, assignment, allowed, transfer_sources=()):
    job_id = assignment["id"]
    model = assignment["model"]
    stage = assignment["stage"]
    if not re.fullmatch(r"[a-f0-9]{24}", job_id):
        raise ValueError("Invalid remote job ID")
    if manager.get(job_id) is not None:
        return
    if model.startswith("transfer:"):
        source = model.removeprefix("transfer:")
        if source not in transfer_sources:
            raise ValueError("Transfer source is disabled on this runner")
        start, end, components = stage.split(":") if isinstance(stage, str) else ("", "", "")
        transfer.selection(source, start, end, components)
        command = [sys.executable, "-m", "smf.transfer", source, start, end, "--components", components]
        manager.start(transfer.LABELS[source], command, paths.REPO_ROOT, kind="data",
                      target=model, lock_group=transfer.LOCKS[source], job_id=job_id)
        return
    target = registry.TRAIN_TARGETS_BY_TYPE.get(model)
    if not target or model not in allowed or not target.available():
        raise ValueError("Model is disabled on this runner")
    resume = isinstance(stage, str) and stage.startswith("from:")
    if resume:
        stage = stage.removeprefix("from:")
    if stage is not None and stage not in {step.stage for step in target.steps}:
        raise ValueError("Stage is disabled on this runner")
    options = Namespace(stage=None if resume else stage, list_only=False, from_stage=stage if resume else None, from_step=1)
    manager.start(target.label, run_command(target, options), target.cwd, kind="run",
                  target=model, lock_group=f"model:{model}", job_id=job_id)


def sync(opener, url, token, manager, allowed, failures):
    transfer_sources = transfer.available_sources()
    recent = manager.list()
    jobs = [job for job in recent if job.status == "running" or len(job.id) == 24]
    included = {job.id for job in jobs}
    jobs.extend(job for job in recent if job.id not in included)
    payload = {
        "remote": bool(allowed), "free_bytes": shutil.disk_usage(paths.DATA_ROOT).free,
        "models": catalog(allowed), "sources": status.all_source_status(),
        "transfers": transfer_sources,
        "jobs": list(failures.values()) + [
            {"id": job.id, "target": job.target, "status": job.status, "started_at": job.started_at,
             "log": redact(job.tail(4000))[-4000:]}
            for job in jobs[:20]
        ],
    }
    data = json.dumps(payload, allow_nan=False).encode()
    request = Request(url, data=data, headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json",
    }, method="POST")
    with opener.open(request, timeout=20) as response:
        result = json.loads(response.read(16384))
    failures.clear()
    for job_id in result["cancel"]:
        if re.fullmatch(r"[a-f0-9]{24}", job_id):
            manager.cancel(job_id)
    assignment = result["assignment"]
    if assignment:
        try:
            if assignment["id"] in result["cancel"]:
                raise ValueError("Cancelled before launch")
            start_assignment(manager, assignment, allowed, transfer_sources)
        except (JobBusy, ValueError, OSError) as exc:
            failures[assignment["id"]] = {
                "id": assignment["id"], "target": assignment["model"], "status": "failed",
                "started_at": time.time(), "log": redact(str(exc)),
            }
    return bool(assignment or any(job.status == "running" for job in jobs))


def run(*, once=False):
    base = os.getenv("SMF_RUNNER_API_URL", "").rstrip("/")
    token = os.getenv("SMF_RUNNER_TOKEN", "")
    parsed = urlsplit(base)
    loopback = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if (not parsed.hostname or parsed.username or parsed.query or parsed.fragment
            or not (parsed.scheme == "https" or (parsed.scheme == "http" and loopback))
            or not re.fullmatch(r"smfrun_[A-Za-z0-9_-]{43}", token)):
        print("Set SMF_RUNNER_API_URL (HTTPS or loopback HTTP) and SMF_RUNNER_TOKEN in .env.")
        return 2
    allowed = set()
    if os.getenv("SMF_RUNNER_REMOTE") == "1":
        allowed = {item.strip() for item in os.getenv("SMF_RUNNER_MODELS", "").split(",") if item.strip()}
    manager = JobManager()
    opener = build_opener(NoRedirect)
    failures = {}
    try:
        while True:
            delay = 15
            try:
                if sync(opener, base + "/api/runner/v1/sync", token, manager, allowed, failures):
                    delay = 5
                if once:
                    return 0
            except (URLError, OSError, ValueError) as exc:
                detail = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
                if isinstance(exc, HTTPError) and exc.headers:
                    ray = exc.headers.get("CF-Ray", "")
                    if re.fullmatch(r"[a-fA-F0-9]+-[A-Z]{3}", ray):
                        detail += f", Cloudflare Ray {ray}"
                    if exc.headers.get("cf-mitigated") == "challenge":
                        detail += ", Cloudflare challenge"
                print(f"Runner sync failed ({detail})", flush=True)
                if once or isinstance(exc, HTTPError) and exc.code in {401, 403}:
                    return 1
            time.sleep(delay)
    except KeyboardInterrupt:
        return 0
