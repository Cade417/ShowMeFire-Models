#!/usr/bin/env python3
"""Local FastAPI dashboard: data-source freshness, model registry, scorecards and
one-click triggers, backed entirely by pipeline/ - no new state,
everything here reads/writes the same manifests, models/config.json, and
experiment JSONLs the CLI scripts already use.

Jobs are the disk-backed ones in pipeline/jobs.py, so this page shows runs started from a terminal
(`smf run ...`) as well as its own, keeps them across a restart, and can cancel any of them.
"""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import guide
from pipeline.jobs import JobBusy, JobManager
from pipeline.registry import DATA_SOURCES_BY_KEY, STAGES, TRAIN_TARGETS_BY_TYPE, detection_confidence_target
from pipeline.status import all_model_status, all_source_status, experiments_for

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="ShowMeFire model-training dashboard")
jobs = JobManager()


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/api/sources")
def list_sources():
    return all_source_status()


@app.post("/api/sources/{key}/run")
def run_source(key: str, dry_run: bool = False, days_back: int | None = None, limit: int | None = None,
                force: bool = False):
    source = DATA_SOURCES_BY_KEY.get(key)
    if source is None:
        raise HTTPException(404, f"Unknown source: {key!r}")
    if not source.available():
        raise HTTPException(409, f"{source.label} is not available (missing script or SMF_SSH_TARGET/SMF_REMOTE_ARCHIVE_DIR)")
    command = source.build_command(dry_run=dry_run, days_back=days_back or source.default_days_back,
                                    limit=limit, force=force)
    return _start(source.label, command, source.script.parent.parent, kind="data", target=key, lock_group=f"data:{key}")


def _start(label, command, cwd, **kwargs):
    try:
        return jobs.start(label, command, cwd, **kwargs).as_dict()
    except JobBusy as busy:
        raise HTTPException(409, str(busy))


@app.get("/api/models")
def list_models():
    return all_model_status()


@app.get("/api/models/{model_type}/experiments")
def model_experiments(model_type: str):
    return experiments_for(model_type)


@app.get("/api/reports")
def list_reports():
    """Every model's scorecard (smf-report-1, see smf/report.py), newest report first."""
    from smf import report
    return report.all_summaries()


@app.post("/api/models/{model_type}/train")
def train_model(model_type: str, from_step: int = 1, stage: str = "", from_stage: str = ""):
    target = TRAIN_TARGETS_BY_TYPE.get(model_type)
    if target is None and model_type == "detection_confidence":
        target = detection_confidence_target()
    if target is None:
        raise HTTPException(404, f"No single-command retrain wired up for {model_type!r} yet "
                                  f"(see docs/pipeline_dashboard.md for how to add one)")
    if not target.available():
        raise HTTPException(409, f"{target.label}'s training script was not found on disk")
    if stage and from_stage:
        raise HTTPException(400, "Choose either a single stage or 'from this stage on', not both")
    for flag in (stage, from_stage):
        if flag and flag not in STAGES:
            raise HTTPException(400, f"Unknown stage {flag!r}; the stages are {', '.join(STAGES)}")
    command = target.build_command()
    if from_step > 1 or stage or from_stage:
        if not target.steps:
            raise HTTPException(409, f"{target.label} is one script; it has no steps or stages to choose from")
        if from_step > 1:
            command += ["--from-step", str(from_step)]
        if stage:
            command += ["--stage", stage]
        if from_stage:
            command += ["--from-stage", from_stage]
    return _start(target.label, command, target.cwd, kind="run", target=model_type, lock_group=f"model:{model_type}")


# --- the guided "Train a model" page (pipeline/guide.py) ---

@app.get("/api/system")
def system_info():
    import shutil

    import paths

    root = paths.DATA_ROOT
    free = shutil.disk_usage(root).free if root.is_dir() else None
    return {"data_root": str(root), "exists": root.is_dir(), "free_bytes": free,
            "running": [job.as_dict() for job in jobs.list(limit=50) if job.status == "running"]}


@app.get("/api/health")
def data_health(refresh: bool = False):
    """Is each dataset up to date? Judged from the files on disk (pipeline/health.py), cached for five minutes."""
    from pipeline import health

    return health.cached(refresh)


@app.get("/api/health/cloudflare")
def data_health_cloudflare():
    """Cloudflare storage and how much of it is safe to free, asked of the running Data Manager."""
    from pipeline import health

    return health.cloudflare()


@app.get("/api/guide/models")
def guide_models():
    """Every model as a card: plain summary, what is registered, and its latest scorecard in one line."""
    from smf import report

    cards = []
    scorecards = {summary["model"]: summary for summary in report.all_summaries(record=False)}
    for row in all_model_status():
        info = guide.describe(row["model_type"])
        summary = scorecards.get(row["model_type"])
        cards.append({
            "model_type": row["model_type"], "label": row["label"], "trainable": row["trainable"],
            "summary": info.get("summary") if info.get("found") else row["train_note"],
            "custom": bool(info.get("custom")), "stages": [s["title"] for s in info.get("stages", [])],
            "stable": (row.get("stable") or {}).get("version"), "beta": (row.get("beta") or {}).get("version"),
            "explain": guide.explain(summary) if summary else None,
            "report_date": summary["generated_at"][:10] if summary else None,
        })
    return cards


@app.get("/api/guide/{model_type}")
def guide_model(model_type: str):
    info = guide.describe(model_type)
    if not info.get("found"):
        raise HTTPException(404, f"{model_type!r} cannot be trained from here")
    return info


@app.get("/api/guide/{model_type}/readiness")
def guide_readiness(model_type: str):
    return guide.readiness(model_type, jobs)


@app.get("/api/guide/{model_type}/compare")
def guide_compare(model_type: str):
    return guide.compare(model_type)


class NewModel(BaseModel):
    name: str
    label: str = ""
    kind: str = "regression"
    target: str = "target"
    date_column: str = "date"
    description: str = ""


@app.post("/api/guide/new-model")
def guide_new_model(body: NewModel):
    from custom_models import targets as custom_targets
    from pipeline import registry

    try:
        made = custom_targets.create(body.name.strip(), body.label, body.kind, body.target.strip() or "target",
                                     body.date_column.strip(), body.description)
    except ValueError as error:
        raise HTTPException(400, str(error))
    registry.reload_custom_targets()
    return made


@app.get("/api/jobs")
def list_jobs():
    return [job.as_dict() for job in jobs.list(limit=50)]


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = jobs.cancel(job_id)
    if job is None:
        raise HTTPException(404, f"Unknown job: {job_id!r}")
    return job.as_dict()


LOG_VIEW_BYTES = 40000


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"Unknown job: {job_id!r}")
    size = job.log_path.stat().st_size if job.log_path.is_file() else 0
    log = job.tail(LOG_VIEW_BYTES)
    truncated = size > LOG_VIEW_BYTES
    if truncated:                       # the cut lands mid-line: drop the partial first line and say so
        log = log.split("\n", 1)[1] if "\n" in log else log
        log = f"... earlier output not shown here ({size - len(log.encode('utf-8', 'replace')):,} bytes) - open the full log ...\n" + log
    return {**job.as_dict(), "log": log, "log_bytes": size, "log_truncated": truncated}


@app.get("/api/jobs/{job_id}/log")
def get_job_log(job_id: str, download: bool = False):
    """The whole log file as plain text (open it in a tab, or download=true to save it)."""
    job = jobs.get(job_id)
    if job is None or not job.log_path.is_file():
        raise HTTPException(404, f"No log for job {job_id!r}")
    name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in job.label).strip("_") or "job"
    headers = {"Content-Disposition": f'{"attachment" if download else "inline"}; filename="{name}-{job.id}.log"',
               "Cache-Control": "no-store"}
    return FileResponse(job.log_path, media_type="text/plain; charset=utf-8", headers=headers)


def main():
    import os

    import uvicorn
    port = int(os.getenv("SMF_DASHBOARD_PORT") or 8787)      # default 8787; set this to run a second copy beside one that is already open
    uvicorn.run("dashboard.app:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    main()
