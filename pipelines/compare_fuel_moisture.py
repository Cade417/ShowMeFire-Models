#!/usr/bin/env python3
"""Head-to-head: the newest fuel_moisture candidate against your LIVE fuel_moisture model, on the same rows.

`retrain_fuel_moisture.py` only compares a candidate with whatever is `stable` in THIS computer's own registry, which is
empty unless a model was promoted here - it says nothing about the model the server is actually running. This scores both
models on exactly the same held-out rows (the frozen test set: whole weeks chosen once by rule and never trained on, the
same ones `train_model.py` evaluates on; see pipeline/frozen_test.py) and writes a scorecard the dashboard shows.

Fairness rules, because comparing two models is easy to get subtly wrong:
  * both models score the identical rows, each with its own feature list (an older model may lack the precipitation features);
  * if the live model's training window is known, only rows AFTER it count - otherwise it would be graded on data it was
    trained on, which flatters it. If it is not known, that is reported as a deferred check, not hidden;
  * "better" must survive a day-by-day resampling (a bootstrap over days), so a lucky stretch of weather is not a win;
  * it also has to hold on dry fuels (the cases fire danger cares about), and the live model's checksum is recorded so you
    can confirm it is the same file the server runs.

Which model is "live"? By default GitHub says so: when the server promotes (or rolls back) a model it marks that model's
source release as a normal release and its predecessor as a pre-release (api/models/live_marker.py), so the live one is the
newest fuel_moisture release that is NOT a pre-release. To override, give one of:
    --incumbent-file  path\\to\\model.json         an XGBoost model file
    --incumbent-tag   fuel_moisture-v0.0.1-beta.6  a GitHub release (needs `gh` signed in and SMF_GITHUB_REPO or --repo)
    --incumbent-stable                              this computer's own registry stable
or set SMF_FUEL_INCUMBENT to a file path or release tag. `--list-releases` shows the releases and which is marked live.

Usage:
    python -m pipelines.compare_fuel_moisture --list-releases
    python -m pipelines.compare_fuel_moisture --incumbent-tag fuel_moisture-v0.0.1-beta.6
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths
from pipeline import frozen_test
from pipeline import headtohead as head_to_head

MIN_ROWS = 500
MIN_DAYS = 30                 # distinct days scored: rows within a day move together, so days are the real sample size
IMPROVEMENT_REQUIRED = head_to_head.IMPROVEMENT_REQUIRED   # 1%; the resampling gate does the noise screening (pipeline/headtohead.py)
DRY_FUEL_PERCENT = 10.0
BOOTSTRAPS = 2000
REPORT_NAME = "fuel_moisture_head_to_head.json"


class CompareError(Exception):
    """A problem the user can fix. Printed as a plain message, no traceback."""


def report_path() -> Path:
    return paths.REPORTS_DIR / REPORT_NAME


def _now() -> str:
    import datetime as dt
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- models -------------------------------------------------------------------------------------------------

def load_model(path: Path):
    """(xgboost model, its feature names). Raises CompareError if the file is not a usable XGBoost model."""
    import xgboost as xgb

    model = xgb.XGBRegressor()
    try:
        model.load_model(str(path))
    except Exception as error:  # noqa: BLE001 - xgboost raises its own error type
        raise CompareError(f"{path.name} is not an XGBoost model file ({str(error)[:120]})") from error
    names = model.get_booster().feature_names
    if not names:
        raise CompareError(f"{path.name} has no feature names stored, so its inputs cannot be matched to the table.")
    return model, list(names)


def find_key(node, key: str, depth: int = 0):
    """The first value stored under `key` anywhere in a nested metadata dict (release metadata nests it a few levels down)."""
    if depth > 6 or not isinstance(node, dict):
        return None
    if isinstance(node.get(key), (dict, list)):
        return node[key]
    for value in node.values():
        found = find_key(value, key, depth + 1)
        if found:
            return found
    return None


def find_training_end(node, depth: int = 0) -> Optional[str]:
    """Search a metadata dict for training_window.end (release metadata nests it a few levels down)."""
    if depth > 5 or not isinstance(node, dict):
        return None
    window = node.get("training_window")
    if isinstance(window, dict) and window.get("end"):
        return str(window["end"])
    for value in node.values():
        found = find_training_end(value, depth + 1)
        if found:
            return found
    return None


def _gh(args: List[str], timeout: int = 180) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["gh", *args], capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as error:
        raise CompareError("The GitHub CLI (`gh`) is not installed or not on PATH.") from error


def github_repo(arg: Optional[str]) -> str:
    repo = arg or os.getenv("SMF_GITHUB_REPO", "").strip()
    if not repo or "/" not in repo:
        raise CompareError("Set SMF_GITHUB_REPO (owner/repo) in model-training/.env, or pass --repo.")
    return repo


def list_releases(repo: Optional[str], timeout: int = 60) -> List[dict]:
    try:
        result = _gh(["release", "list", "--repo", github_repo(repo), "--limit", "100", "--json", "tagName,isPrerelease,publishedAt,name"], timeout)
    except subprocess.TimeoutExpired as error:
        raise CompareError(f"GitHub did not answer within {timeout}s.") from error
    if result.returncode != 0:
        raise CompareError("Could not list releases: " + (result.stderr.strip() or "gh failed") + " (is `gh auth status` signed in?)")
    return [r for r in json.loads(result.stdout or "[]") if str(r.get("tagName", "")).startswith("fuel_moisture")]


def live_release_tag(repo: Optional[str] = None, timeout: int = 60, releases: Optional[List[dict]] = None) -> Optional[Tuple[str, str]]:
    """(tag, note) of the fuel_moisture release GitHub marks as live, or None.

    The server marks the release it runs as a normal release (not a pre-release) when a model is promoted or rolled back
    (api/models/live_marker.py), so the live one is the newest release that is NOT a pre-release."""
    releases = list_releases(repo, timeout) if releases is None else releases
    live = sorted((r for r in releases if not r.get("isPrerelease")), key=lambda r: str(r.get("publishedAt", "")), reverse=True)
    if not live:
        return None
    note = "marked live on GitHub" + (f" (it is one of {len(live)} that are - the newest was used)" if len(live) > 1 else "")
    return live[0]["tagName"], note


REGISTRY_TAG = "registry"
LIVE_FILE = "live.json"


def read_live_record(repo: Optional[str] = None, timeout: int = 60, run=None) -> Optional[dict]:
    """live.json from the `registry` GitHub release (written by the server on promote/rollback; api/models/live_record.py),
    or None when there is no such record yet."""
    run = run or _gh
    with tempfile.TemporaryDirectory(prefix="smf-live-") as tmp:
        try:
            result = run(["release", "download", REGISTRY_TAG, "--repo", github_repo(repo), "--pattern", LIVE_FILE, "--dir", tmp,
                          "--clobber"], timeout)
        except subprocess.TimeoutExpired as error:
            raise CompareError(f"GitHub did not answer within {timeout}s.") from error
        path = Path(tmp) / LIVE_FILE
        if result.returncode != 0 or not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return None
    return record if isinstance(record, dict) else None


def live_model_info(family: str = "fuel_moisture", repo: Optional[str] = None, timeout: int = 60,
                    releases: Optional[List[dict]] = None, record: Optional[dict] = None) -> Optional[dict]:
    """What is live for `family`: {label, tag, asset, sha256, identity, source, note} or None.

    live.json wins (it names the exact model and its checksum, including models trained on the server). With no record yet
    it falls back to the release GitHub marks as not-a-pre-release (api/models/live_marker.py)."""
    if record is None:
        record = read_live_record(repo, timeout)
    entry = ((record or {}).get("families") or {}).get(family)
    if isinstance(entry, dict) and (entry.get("source_release_tag") or entry.get("asset")):
        label = entry.get("identity") or entry.get("source_release_tag") or entry.get("asset")
        return {"label": label, "tag": entry.get("source_release_tag"), "asset": entry.get("asset"), "sha256": entry.get("sha256"),
                "identity": entry.get("identity"), "source": "live.json",
                "note": f"named in live.json (server version {entry.get('server_version')})"}
    found = live_release_tag(repo, timeout, releases=releases)
    if found is None:
        return None
    return {"label": found[0], "tag": found[0], "asset": None, "sha256": None, "identity": None,
            "source": "pre-release flag", "note": found[1] + "; no live.json yet"}


def fetch_live(info: dict, repo: Optional[str] = None) -> dict:
    """Download the live model described by live_model_info() and, when live.json recorded a checksum, verify it."""
    if info.get("tag"):
        incumbent = fetch_release(info["tag"], repo)
    else:
        folder = paths.DATA_ROOT / "incumbent_cache" / "".join(c if c.isalnum() or c in "-_." else "_" for c in info["asset"])
        folder.mkdir(parents=True, exist_ok=True)
        if not any(folder.glob("*.json")):
            result = _gh(["release", "download", REGISTRY_TAG, "--repo", github_repo(repo), "--pattern", info["asset"], "--dir",
                          str(folder), "--clobber"])
            if result.returncode != 0:
                raise CompareError(f"Could not download the live model {info['asset']}: {result.stderr.strip() or 'gh failed'}")
        incumbent = from_folder(folder, f"registry release asset {info['asset']}", info["label"])
    expected = info.get("sha256")
    if expected and sha256_of(incumbent["path"]) != expected:
        raise CompareError(f"The downloaded live model ({sha256_of(incumbent['path'])[:12]}...) does not match the checksum "
                           f"live.json records ({expected[:12]}...). Refusing to compare against the wrong file.")
    incumbent["source"] = f"{info['source']}: {info['label']}"
    return incumbent


def fetch_release(tag: str, repo: Optional[str]) -> dict:
    folder = paths.DATA_ROOT / "incumbent_cache" / "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)
    folder.mkdir(parents=True, exist_ok=True)
    if not any(folder.glob("*.json")):
        result = _gh(["release", "download", tag, "--repo", github_repo(repo), "--dir", str(folder), "--clobber"])
        if result.returncode != 0:
            raise CompareError(f"Could not download release {tag}: {result.stderr.strip() or 'gh failed'}")
    return from_folder(folder, f"GitHub release {tag}", tag)


def from_folder(folder: Path, source: str, label: str) -> dict:
    """The model file + metadata inside a downloaded release folder (the model is the .json xgboost can load)."""
    model_file, training_end, frozen_days = None, None, None
    for candidate in sorted(folder.glob("*.json")):
        try:
            load_model(candidate)
            model_file = model_file or candidate
        except CompareError:
            try:                                           # not a model: it may be the release metadata
                metadata = json.loads(candidate.read_text(encoding="utf-8"))
                training_end = training_end or find_training_end(metadata)
                frozen_days = frozen_days or (find_key(metadata, "frozen_test") or {}).get("test_days")
            except (OSError, ValueError):
                pass
    if model_file is None:
        raise CompareError(f"No XGBoost model file found in {folder}.")
    return {"path": model_file, "source": source, "label": label, "training_end": training_end, "frozen_test_days": frozen_days}


def resolve_incumbent(args) -> Optional[dict]:
    global AUTO_NOTE
    AUTO_NOTE = ""
    if args.incumbent_file:
        path = Path(args.incumbent_file)
        if not path.is_file():
            raise CompareError(f"--incumbent-file not found: {path}")
        return {"path": path, "source": "file", "label": path.name, "training_end": None}
    if args.incumbent_tag:
        return fetch_release(args.incumbent_tag, args.repo)
    if args.incumbent_stable:
        from models.versioning import get_model_entry, load_active_model_path
        try:
            path = load_active_model_path("fuel_moisture", channel="stable")
        except FileNotFoundError as error:
            raise CompareError("This computer's registry has no stable fuel_moisture model.") from error
        entry = (get_model_entry("fuel_moisture").get("stable") or {})
        return {"path": Path(path), "source": "local registry stable", "label": entry.get("version", "stable"),
                "training_end": find_training_end(entry), "frozen_test_days": (find_key(entry, "frozen_test") or {}).get("test_days")}
    spec = os.getenv("SMF_FUEL_INCUMBENT", "").strip()
    if spec:
        if Path(spec).is_file():
            return {"path": Path(spec), "source": "SMF_FUEL_INCUMBENT file", "label": Path(spec).name, "training_end": None}
        return fetch_release(spec, args.repo)
    # Nothing was named: ask GitHub which release the server marked live. Not being able to ask is reported, never fatal.
    try:
        info = live_model_info("fuel_moisture", args.repo)
    except CompareError as error:
        AUTO_NOTE = f"Could not ask GitHub which model is live: {error}"
        return None
    if info is None:
        AUTO_NOTE = "GitHub does not say which fuel_moisture model is live (no live.json, and no release marked live; the server writes both when a model is promoted)."
        return None
    return fetch_live(info, args.repo)


def resolve_candidate(args) -> dict:
    if args.candidate_file:
        path = Path(args.candidate_file)
        if not path.is_file():
            raise CompareError(f"--candidate-file not found: {path}")
        return {"path": path, "version": path.name}
    from models.versioning import get_model_entry, load_active_model_path
    try:
        path = load_active_model_path("fuel_moisture", channel="beta")
    except FileNotFoundError as error:
        raise CompareError("There is no fuel_moisture candidate yet. Train one first (the Train step).") from error
    return {"path": Path(path), "version": (get_model_entry("fuel_moisture").get("beta") or {}).get("version", "beta")}


# --- scoring ------------------------------------------------------------------------------------------------

def holdout_rows(frame: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, dict]:
    """The frozen test rows (pipeline/frozen_test.py): (rows, which of them are extreme weather, the split's summary).

    These are the days no model is ever trained on, the same ones `train_model.py` scores on, so the candidate was never fitted to
    them. Only finished test blocks are included."""
    record = frozen_test.load_or_create("fuel_moisture", frame)
    parts = frozen_test.split(frame, record)
    frozen_test.save(record)
    rows = frame[parts["test"]].reset_index(drop=True)
    return rows, parts["extreme"][parts["test"]], parts["info"]


def predict(model, features: List[str], rows: pd.DataFrame) -> np.ndarray:
    missing = [name for name in features if name not in rows.columns]
    if missing:
        raise CompareError(f"The table is missing columns this model needs: {', '.join(missing)}.")
    return np.asarray(model.predict(rows[features]), dtype=float)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    error = predicted - actual
    total = float(np.sum((actual - actual.mean()) ** 2))
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2))), "bias": float(np.mean(error)),
            "r2": float(1 - np.sum(error ** 2) / total) if total else float("nan"), "rows": int(len(actual))}


def paired_bootstrap(candidate_error: np.ndarray, incumbent_error: np.ndarray, days: np.ndarray,
                     draws: int = BOOTSTRAPS, seed: int = 0) -> Tuple[float, float, float]:
    """(mean, low, high): the 95% range of (candidate MAE - incumbent MAE), resampling whole days with replacement."""
    codes, _ = pd.factorize(days)
    n_days = int(codes.max()) + 1
    difference = candidate_error - incumbent_error
    day_sum = np.bincount(codes, weights=difference, minlength=n_days)
    day_count = np.bincount(codes, minlength=n_days).astype(float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_days, size=(draws, n_days))
    estimates = day_sum[picks].sum(axis=1) / day_count[picks].sum(axis=1)
    return float(day_sum.sum() / day_count.sum()), float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))


def compare(candidate: dict, incumbent: dict, frame: pd.DataFrame) -> dict:
    cand_model, cand_features = load_model(candidate["path"])
    inc_model, inc_features = load_model(incumbent["path"])
    rows, extreme, frozen_info = holdout_rows(frame)
    start, end = rows["obs_time"].min(), rows["obs_time"].max()
    held_out = len(rows)
    keep = rows["target_fm"].notna().to_numpy()
    rows, extreme = rows[keep].reset_index(drop=True), extreme[keep]

    # The candidate's own exam: every frozen test row, whatever the live model had seen. This is what the new model is worth.
    exam_actual = rows["target_fm"].to_numpy(dtype=float)
    exam_pred = predict(cand_model, cand_features, rows)
    exam = {"all": head_to_head.metrics(exam_actual, exam_pred), "rows": int(len(rows)),
            "typical": head_to_head.metrics(exam_actual[~extreme], exam_pred[~extreme]) if (~extreme).any() else None,
            "extreme": head_to_head.metrics(exam_actual[extreme], exam_pred[extreme]) if extreme.any() else None}
    if exam["typical"] and exam["extreme"]:
        exam["balanced_mae"] = 0.5 * exam["typical"]["mae"] + 0.5 * exam["extreme"]["mae"]

    # The comparison rows: only days the live model had not trained on. A row counts as unseen when it is after the live model's
    # training end, or when the live model recorded that it held that day out (models trained under the frozen test set do).
    unseen = None
    training_end = incumbent.get("training_end")
    held_days = set(incumbent.get("frozen_test_days") or [])
    unseen_note = None
    if training_end or held_days:
        times = pd.to_datetime(rows["obs_time"], utc=True)
        later = (times > pd.to_datetime(training_end, utc=True)).to_numpy() if training_end else np.zeros(len(rows), dtype=bool)
        held = times.dt.strftime("%Y-%m-%d").isin(held_days).to_numpy()
        use = later | held
        rows, extreme = rows[use].reset_index(drop=True), extreme[use]
        unseen = len(rows)
        if held_days:
            unseen_note = (f"rows after {training_end or 'its training end'}, plus the {len(held_days)} days the live model recorded as held out of its training")

    actual = rows["target_fm"].to_numpy(dtype=float)
    if len(actual) == 0:
        raise CompareError("No frozen test rows are left to score after removing rows the live model was trained on. "
                           "More finished test weeks are needed after the live model's training end.")
    cand_pred, inc_pred = predict(cand_model, cand_features, rows), predict(inc_model, inc_features, rows)
    days = pd.to_datetime(rows["obs_time"], utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    # "Dry" is chosen by what the LIVE model predicts, which is known before the answer. Choosing rows by the actual value
    # instead (actual <= 10) flatters whichever model under-predicts more, because low actuals are where a low guess wins.
    verdict = head_to_head.judge(
        family="fuel_moisture", actual=actual, candidate_pred=cand_pred, incumbent_pred=inc_pred, days=days, subset=inc_pred <= DRY_FUEL_PERCENT,
        subset_gate="dry_fuel_mae_no_worse", subset_note=f"rows where the live model predicts {DRY_FUEL_PERCENT:g}% or less",
        incumbent_training_end=training_end, extreme=extreme, unseen_note=unseen_note)
    verdict["metrics"]["dry_fuels"] = verdict["metrics"].pop("critical_subset")
    verdict.update({
        "holdout": {"start": str(start), "end": str(end), "rows_in_holdout": held_out, "rows_scored": len(actual), "days_scored": verdict["distinct_days"],
                    "rows_after_live_training_end": unseen},
        "frozen_test": {**frozen_info, "candidate_exam": exam},
        "candidate": {"version": candidate["version"], "sha256": sha256_of(candidate["path"]), "features": cand_features},
        "live_model": {"source": incumbent["source"], "label": incumbent["label"], "sha256": sha256_of(incumbent["path"]),
                       "features": inc_features, "training_end": training_end, "held_out_days": len(held_days)}})
    return verdict


def write_report(report: dict) -> Path:
    path = report_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(path)
    return path


AUTO_NOTE = ""        # why the automatic "which release is live?" lookup found nothing (set by resolve_incumbent)


def no_incumbent_report(candidate: dict) -> dict:
    why = AUTO_NOTE or "No live model was named."
    return {"generated_at": _now(), "model": "fuel_moisture", "overall_pass": None, "failed_gates": [],
            "gates": [{"name": "live_model_available", "status": "deferred",
                       "note": f"{why} The new model was not compared with it. Mark the live release on GitHub, or set SMF_FUEL_INCUMBENT "
                               "(a model file or a GitHub release tag)."}],
            "candidate": {"version": candidate["version"], "sha256": sha256_of(candidate["path"])},
            "plain_summary": "Not compared with the live model: none was configured."}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--incumbent-file")
    parser.add_argument("--incumbent-tag")
    parser.add_argument("--incumbent-stable", action="store_true")
    parser.add_argument("--candidate-file", help="Score this model file instead of the newest local beta")
    parser.add_argument("--repo", help="owner/repo for GitHub releases (default SMF_GITHUB_REPO)")
    parser.add_argument("--list-releases", action="store_true", help="List the fuel_moisture releases on GitHub and exit")
    args = parser.parse_args(argv)
    try:
        if args.list_releases:
            releases = list_releases(args.repo)
            for r in releases:
                print(f"{r['tagName']:40} {'pre-release' if r['isPrerelease'] else 'release':12} {str(r['publishedAt'])[:10]}")
            live = live_release_tag(args.repo, releases=releases)
            print("\n" + (f"Marked live on GitHub: {live[0]}" if live else "No release is marked live on GitHub (all are pre-releases)."))
            print(f"{len(releases)} fuel_moisture release(s). Pass one with --incumbent-tag, or set SMF_FUEL_INCUMBENT.")
            return 0
        candidate = resolve_candidate(args)
        incumbent = resolve_incumbent(args)
        if incumbent is None:
            report = no_incumbent_report(candidate)
            print(report["plain_summary"])
            print(f"Wrote {write_report(report)}")
            return 0
        data_path = paths.TRAINING_DATA_DIR / "final_training_data.csv"
        if not data_path.is_file():
            raise CompareError(f"The training table is missing: {data_path}. Run the Train step first.")
        frame = pd.read_csv(data_path, parse_dates=["obs_time"])
        report = compare(candidate, incumbent, frame)
    except CompareError as error:
        print(f"\n{error}")
        return 2
    print(report["plain_summary"])
    for gate in report["gates"]:
        print(f"  [{gate['status']:8}] {gate['name']}")
    print(f"Live model: {report['live_model']['label']}  sha256 {report['live_model']['sha256'][:16]}...  (match this to the server's stable model)")
    print(f"Wrote {write_report(report)}")
    print("PASS" if report["overall_pass"] else "FAIL: " + ", ".join(report["failed_gates"]))
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
