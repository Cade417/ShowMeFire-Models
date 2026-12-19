"""The `smf` command line. See smf/__init__.py for the verbs."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

RELEASE_WORDS = {"assets": "registry beta, then pipelines/publish_release.py", "archive": "one checksummed archive", "": "none"}


def _registry():
    from pipeline import registry           # imported late: importing it creates the data folders (paths.py)
    return registry


def find_target(name: str):
    """The registered train target called `name`, or None. `detection_confidence` lives in the API checkout."""
    registry = _registry()
    return registry.TRAIN_TARGETS_BY_TYPE.get(name) or (registry.detection_confidence_target() if name == "detection_confidence" else None)


def stage_summary(target) -> str:
    """'build > train > evaluate > register', or 'one script' for a target with no declared steps."""
    return " > ".join(dict.fromkeys(step.stage for step in target.steps)) if target.steps else "one script"


def cmd_list(_args) -> int:
    registry = _registry()
    width = max(len(target.model_type) for target in registry.TRAIN_TARGETS)
    for target in registry.TRAIN_TARGETS:
        ready = "" if target.available() else "   [not runnable: see `smf run " + target.model_type + " --list`]"
        print(f"{target.model_type:{width}}  {target.label}{ready}")
        print(f"{'':{width}}  stages: {stage_summary(target)}"
              f" | report: {target.report_path.name if target.report_path else 'none'}"
              f" | release: {RELEASE_WORDS[target.release]}")
    print(f"\n{len(registry.TRAIN_TARGETS)} models. Data sources: {', '.join(source.key for source in registry.DATA_SOURCES)}")
    return 0


def cmd_status(args) -> int:
    from pipeline import run as data_run
    from pipeline import status

    if not args.model:
        from pipeline import health
        from smf import keepup

        # The real freshness first (from the files). The downloaders' own records below can lag it by weeks, because
        # unpacking a bundle never updates them; that gap was mistaken for stale data more than once.
        keepup.print_data_on_disk(health.build())
        print()
        data_run.report_status()
        print("\n=== Models ===")
    rows = [row for row in status.all_model_status() if not args.model or row["model_type"] == args.model]
    if not rows:
        print(f"No model called {args.model!r}. Try `smf list`.")
        return 2
    for row in rows:
        versions = ", ".join(f"{channel} {row[channel]['version']}" for channel in ("stable", "beta") if row.get(channel)) or "nothing registered"
        print(f"   {row['model_type']}: {versions}" + ("" if row["trainable"] else " (not runnable here)"))
        if args.model and row.get("train_note"):
            print(f"      {row['train_note']}")
    return 0


def cmd_models(args) -> int:
    import json

    from pipeline import model_ledger

    ledger, remote = model_ledger.sync(remote=args.refresh)
    if args.json:
        print(json.dumps(ledger, indent=1))
        return 0
    print("=== Models: one row per version. The name is built from the file's checksum, so it is the same on every machine ===")
    for line in model_ledger.format_table(ledger, args.family, args.all):
        print(line)
    print()
    checked = ledger.get("remote_checked_at")
    print(f"GitHub and the server (what is published and live): {'checked ' + checked if checked else 'never checked'}"
          + ("" if args.refresh else "  - add --refresh to ask GitHub now"))
    if remote:
        print(f"  {remote}")
    warning = model_ledger.identity_agreement()
    if warning:
        print(f"\nWARNING: {warning}")
    return 0


def cmd_keepup(args) -> int:
    from smf import keepup
    return keepup.run(args)


def cmd_doctor(_args) -> int:
    from scripts import check_environment
    return check_environment.summarize(check_environment.run_all())


def cmd_data(args) -> int:
    from pipeline import run as data_run

    registry = _registry()
    unknown = [key for key in args.sources if key not in registry.DATA_SOURCES_BY_KEY]
    if unknown:
        print(f"Unknown data source(s): {', '.join(unknown)}. Known: {', '.join(registry.DATA_SOURCES_BY_KEY)}")
        return 2
    keys = args.sources or data_run.ordered_keys()
    code = data_run.run_sync(keys, dry_run=args.dry_run, days_back=args.days_back, limit=args.limit, workers=args.workers,
                             force=args.force, skip_doctor=args.skip_doctor)
    print()
    data_run.report_status()
    return code


def run_command(target, args) -> Optional[List[str]]:
    """The command `smf run` launches for a target, or None when the options do not apply to it."""
    command = target.build_command()
    chain_options = [("--list", args.list_only), ("--stage", args.stage), ("--from-stage", args.from_stage),
                     ("--from-step", args.from_step if args.from_step != 1 else None),
                     ("--skip-gate", getattr(args, "skip_gate", False))]
    used = [(flag, value) for flag, value in chain_options if value]
    if not target.steps:
        return None if used else command
    for flag, value in used:
        command += [flag] if value is True else [flag, str(value)]
    return command


def follow(manager, job, out=None) -> int:
    """Print a job's output as it arrives until it ends. Ctrl+C cancels the job (and everything it started)."""
    out = out or sys.stdout
    position = 0
    try:
        while True:
            status = job.refresh().status
            if job.log_path.is_file():
                with open(job.log_path, "rb") as handle:
                    handle.seek(position)
                    chunk = handle.read()
                position += len(chunk)
                if chunk:
                    out.write(chunk.decode("utf-8", errors="replace"))
                    out.flush()
            if status != "running":
                break
            time.sleep(0.3)
    except KeyboardInterrupt:
        print(f"\nCancelling job {job.id} ...", flush=True)
        job = manager.cancel(job.id) or job
    if job.status != "ok":
        print(f"\n[{job.status}] job {job.id}" + (f", exit {job.returncode}" if job.returncode is not None else "")
              + f". Log: {job.log_path}", flush=True)
    return {"ok": 0, "failed": job.returncode or 1}.get(job.status, 130)


def cmd_run(args) -> int:
    target = find_target(args.model)
    if target is None:
        print(f"No model called {args.model!r}. Try `smf list`.")
        return 2
    if not target.steps and args.list_only:
        print(f"{target.label}: one script, no separate stages\n  $ {' '.join(target.build_command()[1:])}")
        if target.note:
            print(f"  {target.note}")
        return 0
    if not target.available():
        print(f"{target.label} cannot run here: " + (target.note or "a step's script is missing."))
        return 2
    command = run_command(target, args)
    if command is None:
        print(f"{target.label} is one script with no separate stages; run it whole with `smf run {args.model}`.")
        return 2
    if args.list_only:
        return subprocess.call(command, cwd=str(target.cwd))

    from pipeline.jobs import JobBusy, JobManager

    # A recorded job, so the dashboard (and later the website) sees a run started from the terminal, a second
    # run of the same model is refused, and it can be cancelled from anywhere.
    manager = JobManager()
    try:
        job = manager.start(target.label, command, target.cwd, kind="run", target=target.model_type,
                            lock_group=f"model:{target.model_type}")
    except JobBusy as busy:
        print(f"{busy}. Watch it with `smf jobs`, or stop it with `smf cancel {busy.job.id}`.")
        return 3
    if target.note:
        print(f"Note: {target.note}\n", flush=True)
    print(f"Job {job.id}  (log: {job.log_path})\n", flush=True)
    code = follow(manager, job)
    if code == 0 and target.report_adapter != "none":
        from smf import report

        summary = report.summarize(target)
        if summary is not None:
            report.record_run(summary)
            print()
            report.print_one(summary)
    try:
        from pipeline import model_ledger
        model_ledger.sync()                      # a new version (or a new head-to-head) shows in `smf models` without anyone asking
    except Exception:  # noqa: BLE001 - never let bookkeeping fail a training run
        pass
    return code


def cmd_jobs(args) -> int:
    from pipeline.jobs import JobManager

    jobs = JobManager().list(limit=args.limit)
    if not jobs:
        print("No jobs yet.")
        return 0
    for job in jobs:
        started = time.strftime("%Y-%m-%d %H:%M", time.localtime(job.started_at))
        took = f"{(job.finished_at or time.time()) - job.started_at:,.0f}s"
        print(f"{job.id}  {job.status:9}  {started}  {took:>8}  {job.label}")
    return 0


def cmd_cancel(args) -> int:
    from pipeline.jobs import JobManager

    job = JobManager().cancel(args.job_id)
    if job is None:
        print(f"No job {args.job_id!r}. See `smf jobs`.")
        return 2
    print(f"{job.id}: {job.status}  ({job.label})")
    return 0


def cmd_report(args) -> int:
    from smf import report

    if not args.model:
        report.print_table(report.all_summaries())
        return 0
    target = find_target(args.model)
    if target is None:
        print(f"No model called {args.model!r}. Try `smf list`.")
        return 2
    summary = report.summarize(target)
    if summary is None:
        print(f"{target.label} has no scorecard: " + ("its report format has no adapter yet." if target.report_adapter == "none"
              else f"no report at {target.report_path} yet. Run: smf run {args.model} --stage evaluate"))
        return 1
    report.record_run(summary)
    if args.json:
        import json
        print(json.dumps(summary, indent=1))
    else:
        report.print_one(summary)
    return 0


def cmd_dashboard(_args) -> int:
    from dashboard import app
    print("Dashboard: http://127.0.0.1:8787  (Ctrl+C to stop; running jobs keep going)")
    app.main()
    return 0


def cmd_mirrors(args) -> int:
    from smf import mirrors
    return mirrors.main(args)


def cmd_release(args) -> int:
    from smf.release import release
    return release(find_target(args.model), args)


def cmd_runner(args) -> int:
    from smf.runner import run
    return run(once=args.once)


def cmd_new_model(args) -> int:
    _registry()
    from custom_models import targets
    try:
        made = targets.create(args.name, args.label, args.kind, args.target, args.date_column, args.description)
    except ValueError as error:
        print(f"smf new-model: {error}")
        return 2
    print(f"Created {made['name']}  ({made['folder']})\n")
    print(f"  1. Put your table at   {made['dataset']}")
    print(f"     (a CSV with a '{args.target}' column" + (f", a '{args.date_column}' column" if args.date_column else "") + " and number columns to learn from)")
    print(f"  2. Train it            .\\smf run {made['name']}")
    print(f"  3. Read the scorecard  .\\smf report {made['name']}")
    print(f"\nSettings and notes: {made['readme']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smf", description=__doc__)
    verbs = parser.add_subparsers(dest="verb", required=True)

    verbs.add_parser("list", help="every model: stages, report, release path").set_defaults(func=cmd_list)

    status = verbs.add_parser("status", help="data freshness and registered model versions")
    status.add_argument("model", nargs="?")
    status.set_defaults(func=cmd_status)

    models = verbs.add_parser("models", help="every model version: its one name, where it is (local, published, live, retired), its score")
    models.add_argument("family", nargs="?", help="show every version and its history for this model")
    models.add_argument("--refresh", action="store_true", help="ask GitHub which releases exist and which one the server has live")
    models.add_argument("--all", action="store_true", help="include retired versions")
    models.add_argument("--json", action="store_true", help="print the ledger as JSON")
    models.set_defaults(func=cmd_models)

    keep = verbs.add_parser("keepup", help="unpack downloaded bundles, check the data, say which models to retrain (changes nothing else)")
    keep.add_argument("--source", help="folder of downloaded bundles (default: the one pull_archives.bat remembers)")
    keep.add_argument("--dry-run", action="store_true", help="unpack nothing and leave the ledger alone")
    keep.add_argument("--no-unpack", action="store_true", help="only report")
    keep.add_argument("--why", action="store_true", help="show why some models are never suggested")
    keep.set_defaults(func=cmd_keepup)

    verbs.add_parser("doctor", help="environment check").set_defaults(func=cmd_doctor)

    data = verbs.add_parser("data", help="data pullers")
    pull = data.add_subparsers(dest="action", required=True).add_parser("pull", help="run the pullers (all, or the ones named)")
    pull.add_argument("sources", nargs="*")
    pull.add_argument("--dry-run", action="store_true")
    pull.add_argument("--days-back", type=int)
    pull.add_argument("--limit", type=int)
    pull.add_argument("--workers", type=int)
    pull.add_argument("--force", action="store_true")
    pull.add_argument("--skip-doctor", action="store_true")
    pull.set_defaults(func=cmd_data)

    run = verbs.add_parser("run", help="run a model's chain")
    run.add_argument("model")
    run.add_argument("--list", action="store_true", dest="list_only", help="print the steps and exit")
    run.add_argument("--skip-gate", action="store_true", help="train even if the data gate finds needed data missing or stale")
    select = run.add_mutually_exclusive_group()
    select.add_argument("--stage", help="only the steps of this stage (data, build, train, evaluate, register)")
    select.add_argument("--from-stage", help="from the first step of this stage to the end")
    select.add_argument("--from-step", type=int, default=1, help="resume at this 1-based step")
    run.set_defaults(func=cmd_run)

    jobs = verbs.add_parser("jobs", help="recent jobs, newest first")
    jobs.add_argument("--limit", type=int, default=20)
    jobs.set_defaults(func=cmd_jobs)

    cancel = verbs.add_parser("cancel", help="stop a running job and everything it started")
    cancel.add_argument("job_id")
    cancel.set_defaults(func=cmd_cancel)

    report = verbs.add_parser("report", help="the scorecard of one model, or of every model")
    report.add_argument("model", nargs="?")
    report.add_argument("--json", action="store_true", help="print the smf-report-1 summary as JSON")
    report.set_defaults(func=cmd_report)

    release = verbs.add_parser("release", help="package or publish a model candidate")
    release.add_argument("model")
    release.add_argument("--repo")
    release.add_argument("--version")
    release.add_argument("--out", type=Path, help="archive output directory")
    release.add_argument("--archive-only", action="store_true")
    release.add_argument("--rebuild", action="store_true")
    release.add_argument("--allow-failed", action="store_true")
    release.add_argument("--dry-run", action="store_true", help="show what would be published (identity, tag, assets, evidence) without touching GitHub")
    release.set_defaults(func=cmd_release)

    runner = verbs.add_parser("runner", help="report local training status to the website")
    runner.add_argument("--once", action="store_true")
    runner.set_defaults(func=cmd_runner)

    new = verbs.add_parser("new-model", help="start a new model of your own from a CSV (no code needed)")
    new.add_argument("name", help="short id, lowercase with underscores, e.g. grass_fire_risk")
    new.add_argument("--label", default="", help="the name shown on the dashboard")
    new.add_argument("--kind", choices=("regression", "classification"), default="regression",
                     help="regression predicts a number; classification predicts yes/no (target is 0/1)")
    new.add_argument("--target", default="target", help="the column to predict")
    new.add_argument("--date-column", default="date", help="column used to put old rows in training and new rows in testing (\"\" for none)")
    new.add_argument("--description", default="")
    new.set_defaults(func=cmd_new_model)

    verbs.add_parser("dashboard", help="the local web dashboard, http://127.0.0.1:8787").set_defaults(func=cmd_dashboard)

    mirror = verbs.add_parser("mirrors", help="files shared byte-for-byte with the API repo")
    actions = mirror.add_subparsers(dest="action", required=True)
    check = actions.add_parser("check", help="compare every pair; exit 1 if any differs")
    check.add_argument("--api-root", type=Path)
    sync = actions.add_parser("sync", help="copy one side over the other and update the recorded checksum")
    sync.add_argument("--from", dest="source", choices=("api", "training"), required=True, help="the side that is right")
    sync.add_argument("--pair", action="append", default=[], help="only this pair (repeatable); default: every pair that differs")
    sync.add_argument("--yes", action="store_true", help="write the changes (without it, only show what would change)")
    sync.add_argument("--api-root", type=Path)
    mirror.set_defaults(func=cmd_mirrors)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    # Job logs are UTF-8 and full of emoji status marks. On Windows, output that is redirected to a file or pipe uses the legacy
    # code page, and printing one crashed `smf run` mid-follow (the job itself kept going). Never let a mark kill the CLI.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)
