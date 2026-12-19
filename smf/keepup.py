"""smf keepup: bring this machine up to date and say what needs a human.

    smf keepup                    unpack newly downloaded bundles, check the data, list what to retrain
    smf keepup --dry-run          the same, but unpack nothing
    smf keepup --source DIR       where the downloaded bundles are (default: the folder pull_archives.bat remembers)
    smf keepup --no-unpack        only report

It changes only this machine's training folder: it unpacks bundles that are already downloaded (never overwriting a
file) and rewrites the data ledger. It never trains, releases, or touches the server or R2. Every step it suggests is a
command you run yourself.

Download first with api\\scripts\\pull_archives.bat (keep_up.bat at the repo root runs both, one after the other).
"""
from __future__ import annotations

import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DEST_FILE = REPO_ROOT.parent / "api" / "scripts" / "pull_archives.dest.txt"

# Models the keep-up check watches: how many days the newest data may run ahead of the last training before it says retrain.
# Their data needs come from pipeline/gate.py (REQUIRES), so the two can never disagree about what a model reads.
REFRESH_DAYS: Dict[str, int] = {"fuel_moisture": 30, "ensemble_fire_danger": 30}

# Models it deliberately does not suggest retraining, and why. Edit freely: this is advice text, not logic.
HOLD: Dict[str, str] = {
    "fire_weather_ml": "wait for spring: its labels cover too few months, so more winter data will not help",
    "fire_weather_index": "wait for fire-season data to judge it; the rule-based part does not retrain",
    "fire_risk_fusion": "its fire-history inputs are not refreshed by these bundles",
    "fire_escape": "already has a strong held-out result; the open question is releasing it, not retraining",
    "detection_confidence_v2": "needs more reviewed labels from the review queue, not more weather data",
    "detection_dataset": "rebuilt on demand from the review queue and NERIS, not from these bundles",
    "fuel_moisture_station_sequence": "an old experiment that failed its gates; fuel_moisture replaced it",
    "fuel_moisture_station_hybrid": "an old experiment that failed its gates; fuel_moisture replaced it",
    "fuel_moisture_station_guarded": "an old experiment; fuel_moisture replaced it",
    "fuel_moisture_station_summer_guarded": "an old experiment; fuel_moisture replaced it",
    "fire_danger": "standalone model with no scorecard; not in use",
    "fire_behavior_static": "built from LANDFIRE/3DEP terrain data, which does not change with the weather archive",
}
OUTLOOK = "fire_outlook"


def advise(model: str, trained: Optional[date], data_last: Optional[date], blocks: List[str], refresh_days: int) -> Tuple[str, str]:
    """(state, text) for one watched model. States: blocked, never, retrain, ok."""
    if blocks:
        return "blocked", "the data gate blocks it: " + blocks[0]
    if trained is None:
        return "never", f"never trained here. Run: smf run {model}"
    if data_last is None:
        return "ok", f"last trained {trained}; no data dates to compare"
    ahead = (data_last - trained).days
    if ahead > refresh_days:
        return "retrain", f"last trained {trained}, data now runs to {data_last} ({ahead} days newer). Run: smf run {model}"
    return "ok", f"last trained {trained}, data runs to {data_last} ({max(ahead, 0)} days newer)"


def advise_outlook(records_dir: Path, scorecard_time: Optional[float]) -> Tuple[str, str]:
    """fire_outlook trains on verification records exported by the server's outlook worker, not on the bundles."""
    files = [p for p in records_dir.rglob("*") if p.suffix.lower() in (".parquet", ".csv")] if records_dir.is_dir() else []
    if not files:
        return "waiting", (f"no verification records yet in {records_dir}. The server's outlook worker makes them "
                           "(it must be switched on there); copy its verification/records folder over, then: smf run fire_outlook")
    newest = max(p.stat().st_mtime for p in files)
    if scorecard_time is None or newest > scorecard_time:
        return "retrain", f"{len(files)} record file(s), newer than its last run. Run: smf run {OUTLOOK}"
    return "ok", f"{len(files)} record file(s), nothing newer since its last run"


def archive_folder(explicit: Optional[str]) -> Optional[Path]:
    """The folder of downloaded bundles: --source, then SMF_ARCHIVE_DEST, then what pull_archives.bat remembers."""
    for candidate in (explicit, os.getenv("SMF_ARCHIVE_DEST")):
        if candidate:
            return Path(candidate)
    try:
        text = ARCHIVE_DEST_FILE.read_text(encoding="utf-8").strip().strip('"')
    except OSError:
        return None
    return Path(text) if text else None


def _live_rows(scan: dict) -> List[dict]:
    """Daily datasets that should be growing. The bundles row is left out: it is only the old mirror folder, not where
    downloads land now, so its age says nothing about whether this machine is behind."""
    return [r for r in scan["datasets"] if r["kind"] == "daily" and r["status"] != "not_started" and r["key"] != "bundles"]


def data_lines(scan: dict) -> List[str]:
    """The real freshness of each daily dataset, judged from the files on disk (pipeline/health.py)."""
    rows = _live_rows(scan)
    width = max((len(r["label"]) for r in rows), default=10)
    lines = []
    for row in rows:
        mark = "ok " if row["status"] == "current" else "!! "
        lines.append(f"  {mark}{row['label']:{width}}  {row['headline']}")
    if scan.get("waiting"):
        lines.append(f"  !! {scan['waiting']['text']}")
    return lines


def print_data_on_disk(scan: dict, say=print) -> None:
    say(f"=== Data on disk (judged from the files, scanned in {scan['seconds']}s) ===")
    for line in data_lines(scan):
        say(line)
    behind = [r for r in _live_rows(scan) if r["status"] != "current"]
    say(f"  {len(behind)} of {len(_live_rows(scan))} datasets behind" if behind else f"  All {len(_live_rows(scan))} datasets are current")


def unpack(source: Optional[Path], dry_run: bool, say=print) -> bool:
    """Unpack downloaded bundles into the training folders (pipeline/day_restore.py: local only, never overwrites)."""
    if source is None or not source.is_dir():
        say("=== Unpack downloaded bundles ===")
        say("  skipped: no folder of downloaded bundles found. Run api\\scripts\\pull_archives.bat once (it remembers the folder),"
            " or pass --source.")
        return True
    from pipeline.jobs import JobBusy, JobManager

    command = [sys.executable, "-m", "pipeline.day_restore", "--source", str(source)] + (["--dry-run"] if dry_run else [])
    say(f"=== Unpack downloaded bundles from {source}{' (dry run)' if dry_run else ''} ===")
    manager = JobManager()
    try:
        job = manager.start("keepup: unpack bundles", command, REPO_ROOT, kind="data", target="day_restore", lock_group="data:day_restore")
    except JobBusy as busy:
        say(f"  skipped: already running as job {busy.job.id}")
        return True
    manager.wait(job)
    days = sorted(p.name for p in source.iterdir() if p.is_dir() and p.name[:4].isdigit())
    if days:
        say(f"  downloaded bundles: {len(days)} day(s), newest {days[-1]}")
    tail = []
    if job.log_path.is_file():
        tail = [ln for ln in job.log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()][-3:]
    for line in tail:
        say(f"  {line}")
    if job.status != "ok":
        say(f"  FAILED (exit {job.returncode}). Log: {job.log_path}")
        return False
    return True


def _trained_date(model: str, summary: Optional[dict]) -> Optional[date]:
    """When the model was last trained here: the registered beta's time, else its latest scorecard's."""
    try:
        from models.versioning import get_model_entry

        stamp = (get_model_entry(model).get("beta") or {}).get("trained_at")
        if stamp:
            return datetime.strptime(stamp[:10], "%Y-%m-%d").date()
    except Exception:  # noqa: BLE001 - no registry on this machine yet
        pass
    if summary and summary.get("generated_at"):
        try:
            return datetime.strptime(summary["generated_at"][:10], "%Y-%m-%d").date()
        except ValueError:
            return None
    return None


def model_advice(scan: dict) -> List[Tuple[str, str, str]]:
    """[(model, state, text)] for every registered model, most urgent first."""
    from pipeline import gate, registry
    from smf import report

    import paths

    ledger = scan["ledger"]["datasets"]
    out: List[Tuple[str, str, str]] = []
    for target in registry.TRAIN_TARGETS:
        model = target.model_type
        try:
            summary = report.summarize(target)
        except Exception:  # noqa: BLE001 - a broken report must not hide the others
            summary = None
        if model in REFRESH_DAYS:
            needed = gate.REQUIRES.get(model, [])
            lasts = [date.fromisoformat(ledger[k]["last"]) for k in needed if (ledger.get(k) or {}).get("last")]
            result = gate.check(model, scan=scan)
            state, text = advise(model, _trained_date(model, summary), min(lasts) if lasts else None, result["blocks"], REFRESH_DAYS[model])
        elif model == OUTLOOK:
            path = Path(target.report_path) if target.report_path else None
            state, text = advise_outlook(Path(paths.FIRE_OUTLOOK_RECORDS_DIR), path.stat().st_mtime if path and path.is_file() else None)
        elif not target.available():
            state, text = "hold", "cannot run on this machine"
        else:
            state, text = "hold", HOLD.get(model, "not on the keep-up watch list")
        out.append((model, state, text))
    order = {"blocked": 0, "never": 1, "retrain": 2, "waiting": 3, "ok": 4, "hold": 5}
    return sorted(out, key=lambda row: order.get(row[1], 9))


def print_advice(rows: List[Tuple[str, str, str]], say=print) -> None:
    say("=== What needs you ===")
    labels = {"blocked": "BLOCKED", "never": "TRAIN", "retrain": "RETRAIN", "waiting": "WAITING", "ok": "up to date"}
    shown = [row for row in rows if row[1] in labels]
    width = max((len(r[0]) for r in shown), default=10)
    for model, state, text in shown:
        say(f"  {labels[state]:10} {model:{width}}  {text}")
    held = [row[0] for row in rows if row[1] == "hold"]
    if held:
        say(f"  not suggested: {', '.join(held)}  (reasons: smf keepup --why)")
    todo = [row for row in rows if row[1] in ("retrain", "never")]
    say("")
    say(("Next: " + "; ".join(f"smf run {row[0]}" for row in todo)) if todo else "Nothing to retrain right now.")
    say("Releasing, promoting on the server, and deleting from R2 are never done here; they stay your call.")


def run(args) -> int:
    from pipeline import health

    source = archive_folder(args.source)
    if not args.no_unpack and not unpack(source, args.dry_run):
        return 1
    print()
    scan = health.build(save_ledger=not args.dry_run, with_ledger=True)
    print_data_on_disk(scan)
    print()
    try:
        from pipeline import model_ledger
        model_ledger.sync()                                      # keeps `smf models` current; no network
    except Exception:  # noqa: BLE001 - bookkeeping never blocks the report
        pass
    rows = model_advice(scan)
    if args.why:
        for model, state, text in rows:
            if state == "hold":
                print(f"  {model}: {text}")
        return 0
    print_advice(rows)
    return 0
