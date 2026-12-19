"""Training gate: before a model trains, check the data ledger says the data it needs is actually there.

The ledger (<data root>/ledger.json, written by pipeline/health.py from the real files) lists the days each dataset holds.
The gate rescans first, so it never trusts a stale ledger, then judges the datasets a model reads:

  BLOCK  a required dataset is missing or empty, or its newest day is more than MAX_STALE_DAYS old
  WARN   a recent hole of 3+ days (last 30 days), HRRR files that training will ignore, or downloaded bundles not unpacked

It exists because every earlier failure was a stage silently training on less than what was downloaded. Override with
`--skip-gate` (CLI) or SMF_SKIP_GATE=1; the override is printed so it is never silent either."""
from __future__ import annotations

import os
from datetime import date, timedelta
from typing import Dict, List, Optional

import paths

MAX_STALE_DAYS = 14
HOLE_DAYS = 3
# Datasets a family reads. Families not listed are not gated (their inputs are not day-files in the ledger).
REQUIRES: Dict[str, List[str]] = {
    "fuel_moisture": ["observations", "hrrr", "rtma"],
    "ensemble_fire_danger": ["ensemble", "observations"],
}
# Stages that read data and fit; evaluating or registering an existing candidate needs no fresh data.
GATED_STAGES = {"data", "build", "train"}


def _holes(days: Dict[str, int], today: date, window: int = 30) -> List[dict]:
    have = {date.fromisoformat(d) for d in days}
    missing = [today - timedelta(days=n) for n in range(window, 0, -1) if (today - timedelta(days=n)) not in have]
    out: List[dict] = []
    for d in missing:
        if out and (d - date.fromisoformat(out[-1]["end"])).days == 1:
            out[-1]["end"] = d.isoformat()
            out[-1]["days"] += 1
        else:
            out.append({"start": d.isoformat(), "end": d.isoformat(), "days": 1})
    return [h for h in out if h["days"] >= HOLE_DAYS]


def check(model_type: str, root=None, today: Optional[date] = None, scan: Optional[dict] = None) -> dict:
    """{"gated", "ok", "blocks": [...], "warnings": [...], "used": {dataset: {first, last, days}}}."""
    from pipeline import health

    required = REQUIRES.get(model_type)
    if not required:
        return {"gated": False, "ok": True, "blocks": [], "warnings": [], "used": {}}
    today = today or date.today()
    root = root or paths.DATA_ROOT
    scan = scan or health.build(root=root, today=today, save_ledger=True, with_ledger=True)
    ledger = scan["ledger"]["datasets"]
    blocks: List[str] = []
    warnings: List[str] = []
    used: Dict[str, dict] = {}
    for key in required:
        entry = ledger.get(key) or {}
        days = entry.get("days") or {}
        if not days:
            blocks.append(f"{key}: no dated files in the data folder (status: {entry.get('status', 'missing')}). Restore or copy it first.")
            continue
        last = date.fromisoformat(entry["last"])
        used[key] = {"first": entry["first"], "last": entry["last"], "days": len(days)}
        if (today - last).days > MAX_STALE_DAYS:
            blocks.append(f"{key}: newest day is {entry['last']}, {(today - last).days} days old (limit {MAX_STALE_DAYS}). Training would miss the recent weeks.")
        for hole in _holes(days, today):
            warnings.append(f"{key}: no data for {hole['days']} days, {hole['start']} to {hole['end']}.")
    if "hrrr" in required:
        from core.hrrr_files import training_files

        ignored = training_files(paths.CACHE_HRRR_DIR if root == paths.DATA_ROOT else os.path.join(root, "cache", "hrrr"))[1]
        if ignored:
            warnings.append(f"hrrr: {len(ignored)} file(s) look like HRRR but are not training-convention files, so training ignores them (e.g. {ignored[0]}).")
    waiting = scan.get("waiting")
    if waiting:
        warnings.append(f"{waiting['count']} downloaded bundle day(s) are not unpacked yet ({waiting['first']} to {waiting['last']}); training will not see them.")
    return {"gated": True, "ok": not blocks, "blocks": blocks, "warnings": warnings, "used": used}


def enforce(model_type: str, selected_stages: List[str], say=print, skip: bool = False) -> bool:
    """Run the gate for the stages about to run. Returns False when training must not start."""
    if not (set(selected_stages) & GATED_STAGES):
        return True
    if skip or os.getenv("SMF_SKIP_GATE") == "1":
        say("Data gate SKIPPED by request: training will run on whatever data is present.")
        return True
    result = check(model_type)
    if not result["gated"]:
        return True
    for line in result["warnings"]:
        say(f"  gate warning: {line}")
    if result["ok"]:
        spans = ", ".join(f"{k} {v['first']}..{v['last']} ({v['days']} days)" for k, v in result["used"].items())
        say(f"Data gate passed. Inputs: {spans}")
        return True
    say("Data gate BLOCKED this run - the data it needs is not there:")
    for line in result["blocks"]:
        say(f"  - {line}")
    say("Fix the data, or run with --skip-gate (SMF_SKIP_GATE=1) to train on what is present anyway.")
    return False
