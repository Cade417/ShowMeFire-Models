"""The "Train a model" guide: plain-language descriptions, a readiness check before a run, and an honest
before/after comparison after one.

Pure functions returning plain dicts (the dashboard turns them into JSON and a page). Nothing here starts a
job or changes a file - it only reads the registry, the data manifests and the model reports.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths
from pipeline.registry import TRAIN_TARGETS_BY_TYPE, detection_confidence_target
from pipeline.train_steps import missing_env

STAGE_PLAIN = {
    "data": "Gets the raw data the model learns from.",
    "build": "Turns the raw data into a clean training table.",
    "train": "Teaches the model from the older examples.",
    "evaluate": "Tests it on newer examples it has never seen, and writes the scorecard.",
    "register": "Saves the result as a candidate. It never goes live by itself.",
}
STAGE_TITLE = {"data": "Get data", "build": "Build table", "train": "Train", "evaluate": "Test", "register": "Save candidate"}

# Plain-language text for the built-in models. `fresh=False`: trained on a fixed historical dataset, so how
# recent the weather downloads are does not matter. `needs`: files/folders (under the data folder) that
# nothing in the chain creates, so the run fails without them.
GUIDE: Dict[str, dict] = {
    "fuel_moisture": {"summary": "Predicts how dry dead vegetation is (fuel moisture) from recent weather. The base model the others are compared with.",
                      "fresh": True, "live_model": True},
    "fire_danger": {"summary": "A standalone fire-danger model. Experimental: nothing live uses it yet.", "fresh": True,
                    "needs": [("Fuel-moisture training table", "data/final_training_data.csv", "file",
                               "Created by the fuel-moisture data preparation step.")]},
    "fuel_moisture_station_sequence": {"summary": "Fuel moisture at weather stations from the last several hours of weather (an earlier design, before the safety guards were added).", "fresh": True},
    "fuel_moisture_station_hybrid": {"summary": "Fuel moisture at stations using a search over several model types, then calibrated (hybrid V3).", "fresh": True},
    "fuel_moisture_station_guarded": {"summary": "Guarded fuel-moisture model (V4). Builds a candidate for shadow testing only - it never replaces the live one.", "fresh": True},
    "fuel_moisture_station_summer_guarded": {"summary": "Summer-only guarded fuel-moisture model (V5), offline beta.", "fresh": True},
    "fire_behavior_static": {"summary": "Builds the fixed ground map (fuel types, slope, elevation) other fire-behavior models use. Nothing is learned from weather.", "fresh": False},
    "fire_risk_fusion": {"summary": "Fire risk per county-day from weather, using a statistical model (Poisson GLM).", "fresh": False,
                         "needs": [("Labeled county-day table 2014-2020", "risk_fusion/labeled_panel_2014_2020.csv", "file",
                                    "Built once from the weather panel and the fire-occurrence export; nothing here rebuilds it.")]},
    "fire_weather_ml": {"summary": "A model that imitates the hourly fire-weather index at stations.", "fresh": True},
    "fire_weather_index": {"summary": "The fire-weather danger index. The weights are fixed; only the category cutoffs (low, high, extreme...) are calibrated.", "fresh": True},
    "ensemble_fire_danger": {"summary": "Fire danger from the HREF/REFS ensemble forecasts, as a probability.", "fresh": True},
    "nexgen_firewx": {"summary": "NEXGEN-FIREWX forecasts station weather and reviews Elevated, Critical and Extreme fire danger. Advisory beta with separate historical and modern evaluation.", "fresh": True},
    "fire_outlook": {"summary": "The seven-day fire outlook: checks past forecasts against what happened and calibrates them.", "fresh": True,
                     "needs": [("Verification records", "fire_outlook/verification", "dir",
                                "Exported by the fire-outlook worker on the server.")]},
    "fire_escape": {"summary": "How likely a fire is to escape initial attack and grow past 10 acres. Two models: county-day weather only (the good one) and fire-by-fire.",
                    "fresh": False, "time": "About an hour end to end once the data is down (the first download is longer).",
                    "needs": [("Fire-department records (NERIS export)", "fire_escape/source/neris/neris_mo_outdoor.geojson", "file",
                               "Export from NERIS and save it at this path."),
                              ("Fuel rasters (LANDFIRE)", "static/source", "dir", "Run the fire-behavior static download first.")]},
    "detection_dataset": {"summary": "Builds the table used to teach the system which satellite detections are real fires. Learns nothing itself.", "fresh": False,
                          "needs": [("Detection training export", "fire_labels", "dir", "Run the API's export_detection_training_data.py.")]},
    "detection_confidence_v2": {"summary": "Scores satellite detections for 'is this a real fire?'. Shadow mode only - it makes no decisions.", "fresh": False},
    "detection_confidence": {"summary": "The detection-confidence model that lives in the API repository.", "fresh": False},
}


def _target(model_type: str):
    return TRAIN_TARGETS_BY_TYPE.get(model_type) or (detection_confidence_target() if model_type == "detection_confidence" else None)


def _plain_for_step(step) -> str:
    return STAGE_PLAIN.get(step.stage, "")


def describe(model_type: str) -> dict:
    """What the model is, in plain words, and its steps grouped by stage."""
    target = _target(model_type)
    if target is None:
        return {"model_type": model_type, "found": False}
    info = GUIDE.get(model_type, {})
    steps = target.steps or []
    if steps:
        step_list = [{"index": i, "label": s.label, "stage": s.stage, "stage_title": STAGE_TITLE.get(s.stage, s.stage)}
                     for i, s in enumerate(steps, 1)]
    else:
        step_list = [{"index": 1, "label": target.label + " (one script, start to finish)", "stage": "train", "stage_title": "Train"}]
    stages = []
    for item in step_list:
        if not stages or stages[-1]["stage"] != item["stage"]:
            stages.append({"stage": item["stage"], "title": item["stage_title"], "plain": STAGE_PLAIN.get(item["stage"], ""), "steps": []})
        stages[-1]["steps"].append(item["index"])
    custom = bool(target.custom)
    return {"model_type": model_type, "found": True, "label": target.label, "custom": custom,
            "summary": info.get("summary") or ("Your own model, trained on your own table." if custom else target.label),
            "time": info.get("time"), "note": target.note, "steps": step_list, "stages": stages,
            "can_pick_stage": bool(steps), "release": target.release}


# --- readiness ----------------------------------------------------------------------------------------------

def _check(cid: str, level: str, title: str, detail: str = "", fix: Optional[dict] = None) -> dict:
    return {"id": cid, "level": level, "title": title, "detail": detail, "fix": fix}


_DATE = re.compile(r"(20\d{2})-(\d{2})-(\d{2})|(20\d{2})(\d{2})(\d{2})")


def _latest_date(text: Optional[str]) -> Optional[date]:
    match = _DATE.search(text or "")
    if not match:
        return None
    groups = [g for g in match.groups() if g]
    try:
        return date(int(groups[0]), int(groups[1]), int(groups[2]))
    except ValueError:
        return None


def data_freshness(today: Optional[date] = None, report: Optional[dict] = None) -> List[dict]:
    """The feeds weather-trained models depend on, with how old each one's newest day is.

    Judged from the files in the data folder (pipeline/health.py), NOT from each downloader's own manifest: restoring
    nightly bundles adds files without updating those manifests, so they look weeks stale while the data is there."""
    from pipeline import health

    report = report or health.build(today=today)
    wanted = {"observations": "Station observations", "rtma": "Weather analyses (RTMA)", "hrrr": "HRRR forecasts"}
    return [{"key": row["key"], "label": wanted[row["key"]], "latest": row["last"], "age_days": row["age_days"],
             "pending": 0, "failed": 0, "available": True} for row in report["datasets"] if row["key"] in wanted]


_LIVE_CACHE: dict = {"at": 0.0, "value": None}


def live_model_status(cache_seconds: int = 300) -> dict:
    """Which live model the fuel-moisture comparison will use: {"state": env|github|none|unknown, ...}. The GitHub lookup is
    cached for a few minutes and given a short timeout so the page never hangs on it."""
    named = os.getenv("SMF_FUEL_INCUMBENT", "").strip()
    if named:
        return {"state": "env", "label": named}
    if _LIVE_CACHE["value"] is not None and time.time() - float(_LIVE_CACHE["at"]) < cache_seconds:
        return _LIVE_CACHE["value"]  # type: ignore[return-value]
    try:
        from pipelines import compare_fuel_moisture as compare

        info = compare.live_model_info("fuel_moisture", timeout=10)
        result = {"state": "github", "label": info["label"], "note": info["note"]} if info else {"state": "none"}
    except Exception as error:  # noqa: BLE001 - includes CompareError: no gh, not signed in, offline, no SMF_GITHUB_REPO
        result = {"state": "unknown", "reason": str(error)[:200]}
    _LIVE_CACHE.update(at=time.time(), value=result)
    return result


def unmined_days(today: Optional[date] = None, horizon_days: int = 400) -> Optional[dict]:
    """Downloaded HRRR days the fuel-moisture training table does not use yet (read-only look at the snapshots table)."""
    import sqlite3

    db = Path(paths.DB_PATH)
    if not db.is_file():
        return None
    since = ((today or date.today()) - timedelta(days=horizon_days)).isoformat()
    try:
        connection = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        try:
            days = [r[0] for r in connection.execute(
                "SELECT snapshot_date FROM snapshots WHERE is_processed = 0 AND snapshot_date >= ? ORDER BY snapshot_date", (since,))]
        finally:
            connection.close()
    except sqlite3.Error:
        return None
    return {"count": len(days), "first": days[0], "last": days[-1]} if days else None


def last_run(model_type: str, manager) -> Optional[dict]:
    for job in manager.list(limit=200):
        if job.kind == "run" and job.target == model_type:
            tail = job.tail(8000)
            resume = re.findall(r"--from-step (\d+)", tail)
            return {"id": job.id, "status": job.status, "started_at": job.started_at, "finished_at": job.finished_at,
                    "resume_from": int(resume[-1]) if resume and job.status == "failed" else None}
    return None


def readiness(model_type: str, manager, today: Optional[date] = None) -> dict:
    """Everything that could make a run fail or mislead, checked before it starts. verdict: ready | warnings | blocked."""
    target = _target(model_type)
    if target is None:
        note = ("SMF_API_REPO_ROOT is not set in model-training/.env, or the API checkout was not found there."
                if model_type == "detection_confidence"
                else "This model has no one-click training here. Its steps are run by hand - see the runbook in model-training/docs.")
        return {"model_type": model_type, "verdict": "blocked", "checks": [_check("target", "bad", "This model cannot be trained here", note)], "last_run": None}

    checks: List[dict] = []
    if not target.trainable:
        checks.append(_check("trainable", "bad", "This model cannot be trained from here", target.note))
    elif not target.available():
        missing = [s.label for s in target.steps if not s.available()] if target.steps else [target.label]
        checks.append(_check("scripts", "bad", "Some of the model's scripts are missing", "Missing: " + "; ".join(missing)))
    else:
        checks.append(_check("scripts", "ok", "The model's scripts are all present"))

    root = paths.DATA_ROOT
    if not root.is_dir():
        checks.append(_check("data_root", "bad", "The data folder does not exist", f"{root} - check SMF_DATA_ROOT in model-training/.env."))
    else:
        free_gb = shutil.disk_usage(root).free / 1e9
        level = "bad" if free_gb < 1 else "warn" if free_gb < 10 else "ok"
        checks.append(_check("disk", level, f"{free_gb:,.0f} GB free in the data folder", f"Training reads and writes under {root}."))

    needed_env = missing_env([arg for step in (target.steps or []) for arg in step.args])
    if needed_env:
        checks.append(_check("env", "bad", "Some settings are missing", "Set " + ", ".join(needed_env) + f" in {paths.REPO_ROOT / '.env'}."))

    if model_type == "fuel_moisture":
        backlog = unmined_days(today)
        if backlog:
            checks.append(_check("unmined", "warn", f"{backlog['count']} downloaded day(s) are not in the training table yet ({backlog['first']} to {backlog['last']})",
                                 "Training reaches back 180 days, so the next run will include them (it takes a few minutes longer than usual). "
                                 "Anything older needs `--extract-full-history`."))
        else:
            checks.append(_check("unmined", "ok", "Every downloaded day is already in the training table"))

    if GUIDE.get(model_type, {}).get("live_model"):
        live = live_model_status()
        title = "Live model to compare against: "
        if live["state"] == "env":
            checks.append(_check("live_model", "ok", title + f"{live['label']} (named in SMF_FUEL_INCUMBENT)"))
        elif live["state"] == "github":
            checks.append(_check("live_model", "ok", title + f"{live['label']} ({live['note']})"))
        elif live["state"] == "none":
            checks.append(_check("live_model", "warn", title + "none is marked live on GitHub",
                                 "The new model will be trained but NOT compared with the one on the server. The server marks a release live when a "
                                 "model is promoted there; until then, set SMF_FUEL_INCUMBENT in model-training/.env to a model file or release tag "
                                 "(`python -m pipelines.compare_fuel_moisture --list-releases` shows the releases)."))
        else:
            checks.append(_check("live_model", "warn", title + "could not check GitHub", live.get("reason", "")))

    for label, rel, kind, how in GUIDE.get(model_type, {}).get("needs", []):
        path = root / rel
        present = path.is_dir() if kind == "dir" else path.is_file()
        if present and kind == "dir":
            present = next(path.iterdir(), None) is not None
        checks.append(_check(f"needs:{rel}", "ok" if present else "bad", f"{label}: " + ("found" if present else "missing"),
                             "" if present else f"Expected at {path}. {how}"))

    if target.custom:
        dataset = root / "custom" / model_type / "dataset.csv"
        checks.append(_check("dataset", "ok" if dataset.is_file() else "bad", "Your table: " + ("found" if dataset.is_file() else "missing"),
                             "" if dataset.is_file() else f"Put a CSV at {dataset} with a target column (and a date column). See the model's README."))

    if GUIDE.get(model_type, {}).get("fresh", False):
        from pipeline import health

        try:
            scan = health.build(today=today)
        except Exception:  # noqa: BLE001 - a scan problem must not stop a readiness check
            scan = None
        feeds = data_freshness(today, scan) if scan else data_freshness(today)
        waiting = (scan or {}).get("waiting")
        if waiting:
            checks.append(_check("waiting", "warn", f"{waiting['count']} downloaded day(s) of data are not unpacked yet",
                                 waiting["text"] + " Training would not see them until then.", waiting["fix"]))
        stale = [f for f in feeds if f["age_days"] is not None and f["age_days"] > 7 and f["key"] != "hrrr"]
        if not any(f["age_days"] is not None for f in feeds):
            checks.append(_check("fresh", "warn", "No downloaded weather data was found in the data folder",
                                 f"Nothing is recorded under {root}. Copy your data there (Data Manager -> Transfer) and restore it first.",
                                 {"kind": "source", "key": "day_restore", "label": "Restore bundles now"}))
        elif stale:
            worst = max(stale, key=lambda f: f["age_days"])
            fix = {"kind": "source", "key": "day_restore", "label": "Restore newest bundles now"}
            checks.append(_check("fresh", "warn", f"The newest data is {worst['age_days']} days old ({worst['label']}, {worst['latest']})",
                                 "Training still works, but it will not learn from the last weeks. If newer bundles are on your Data Manager drive, "
                                 "copy them into the data folder and restore them first.", fix))
        else:
            checks.append(_check("fresh", "ok", "Data is up to date (within a week)"))

    holder = manager.holder(f"model:{model_type}")
    if holder is not None:
        checks.append(_check("running", "bad", "This model is already training", f"Job {holder.id} is still running. Wait for it, or cancel it from the Jobs list."))
    else:
        others = [j for j in manager.list(limit=50) if j.status == "running" and j.kind == "run"]
        if others:
            checks.append(_check("busy", "warn", f"{others[0].label} is training right now",
                                 "Two training runs at once share the same disk and slow each other down."))

    verdict = "blocked" if any(c["level"] == "bad" for c in checks) else "warnings" if any(c["level"] == "warn" for c in checks) else "ready"
    return {"model_type": model_type, "label": target.label, "verdict": verdict, "checks": checks, "last_run": last_run(model_type, manager)}


# --- comparison ---------------------------------------------------------------------------------------------

def _pct(better_by: float) -> str:
    return f"{abs(better_by) * 100:.1f}%"


def explain(summary: Optional[dict]) -> dict:
    """The scorecard in plain words: {"level": good|bad|warn|none, "title", "lines": [...]}."""
    if summary is None:
        return {"level": "none", "title": "No test results yet",
                "lines": ["Run the test stage (or the whole chain) and the scorecard will appear here."]}
    lines: List[str] = []
    headline = summary.get("headline")
    if headline and headline.get("baseline_value") is not None:
        value, base, higher = headline["value"], headline["baseline_value"], headline["higher_is_better"]
        better = value > base if higher else value < base
        gap = (value - base) / abs(base) if base else 0.0
        lines.append(f"On data it never saw, the model's {headline['name']} was {value:.4g}; the best simple baseline "
                     f"({headline['baseline']}) scored {base:.4g}. The model is {'better' if better else 'NOT better'} by {_pct(gap)}.")
    elif headline:
        lines.append(f"Headline {headline['name']}: {headline['value']:.4g} (no baseline to compare with).")
    failed = [g for g in summary.get("gates", []) if g["status"] == "fail"]
    passed = [g for g in summary.get("gates", []) if g["status"] == "pass"]
    if summary.get("advisory_only"):
        lines.append("This report is advisory only: it should not be used to decide anything on its own.")
    if summary["overall_pass"] is True:
        return {"level": "good", "title": f"Passed all {len(passed)} checks" if passed else "Passed", "lines": lines}
    if summary["overall_pass"] is False:
        lines.append("It failed: " + ", ".join(g["name"].replace("_", " ") for g in failed) + "." if failed else "It did not pass.")
        return {"level": "bad", "title": f"Did not pass ({len(failed)} of {len(summary.get('gates', []))} checks failed)" if failed else "Did not pass", "lines": lines}
    return {"level": "warn", "title": "No pass/fail verdict", "lines": lines + ["This report has no pass/fail gates, so judge it from the numbers."]}


def compare(model_type: str) -> dict:
    """Latest scorecard, in plain words, beside what is registered now and how the headline moved since last time."""
    from smf import report
    from models.versioning import get_model_entry
    from pipelines.experiment_log import read_experiments

    target = _target(model_type)
    if target is None:
        return {"model_type": model_type, "found": False}
    summary = None
    try:
        summary = report.summarize(target)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"model_type": model_type, "found": True, "summary": None, "explain": {"level": "warn", "title": "The report could not be read", "lines": [str(error)]},
                "registered": {}, "history": [], "change": None}
    entry = get_model_entry(model_type)
    history = []
    for row in read_experiments(model_type)[-10:]:
        metrics = row.get("metrics") or {}
        scalar = {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        history.append({"when": row.get("timestamp"), "version": row.get("beta_version"), "overall_pass": metrics.get("overall_pass"), "numbers": scalar})
    change = None
    if summary and summary.get("headline"):
        name = summary["headline"]["name"]
        earlier = [h for h in history if name in h["numbers"] and h["when"] and h["when"][:10] != str(summary["generated_at"])[:10]]
        if earlier:
            before = earlier[-1]["numbers"][name]
            now_value = summary["headline"]["value"]
            lower_better = not summary["headline"]["higher_is_better"]
            improved = now_value < before if lower_better else now_value > before
            change = {"metric": name, "before": before, "now": now_value, "when": earlier[-1]["when"], "improved": improved,
                      "text": f"{name} moved from {before:.4g} to {now_value:.4g} since {earlier[-1]['when'][:10]} ({'better' if improved else 'worse'})."}
    return {"model_type": model_type, "found": True, "summary": summary, "explain": explain(summary),
            "registered": {"stable": entry.get("stable"), "beta": entry.get("beta")}, "history": history, "change": change}
