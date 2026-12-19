"""Shared engine behind every model made with `smf new-model` (or the dashboard's "New model" button).

A custom model is a folder `custom_models/<name>/` holding a `config.json` and four tiny wrapper files
(build / train / evaluate / register) that call the functions below. You give it one table - a CSV with a
`target` column and numeric feature columns, ideally a `date` column - and it runs the same honest chain the
built-in models use:

    build     split the table by TIME (the newest rows are the test set) and check for leakage
    train     fit an XGBoost model on the older rows only
    evaluate  score it on the newer rows it never saw, against a "just guess the average" baseline,
              and write a report the dashboard shows as the model's scorecard
    register  only if the report passed: mark the candidate ready (it never goes live by itself)

Everything lives under <SMF_DATA_ROOT>/custom/<name>/ :  dataset.csv (yours), work/, candidate/, report.json.
Nothing here touches the shared model registry or any other model.

To change what a step does, edit that model's own wrapper file - the wrappers are meant to be edited.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = {
    "kind": "regression",          # "regression" (predict a number) or "classification" (predict yes/no, target is 0/1)
    "target": "target",            # the column to predict
    "date_column": "date",         # used to split old -> train, new -> test. Leave "" if the table has no dates.
    "drop_columns": [],            # columns to ignore (ids, names, anything that would give the answer away)
    "test_fraction": 0.2,          # newest 20% of the rows are held out for testing
    "min_train_rows": 200,
    "min_test_rows": 50,
    "improvement_required": 0.05,  # must beat the guess-the-average baseline by at least 5%
    "model": {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.9, "colsample_bytree": 0.9},
}


class CustomModelError(Exception):
    """A problem the user can fix (missing file, bad column). Printed as a plain message, no traceback."""


def work_dir(name: str) -> Path:
    return paths.DATA_ROOT / "custom" / name


def dataset_path(name: str) -> Path:
    return work_dir(name) / "dataset.csv"


def report_path(name: str) -> Path:
    return work_dir(name) / "report.json"


def load_config(name: str) -> dict:
    path = PACKAGE_DIR / name / "config.json"
    if not path.is_file():
        raise CustomModelError(f"No config for model {name!r} (expected {path}).")
    try:
        user = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise CustomModelError(f"{path} is not valid JSON: {error}") from error
    config = {**DEFAULT_CONFIG, **user, "model": {**DEFAULT_CONFIG["model"], **(user.get("model") or {})}}
    if config["kind"] not in ("regression", "classification"):
        raise CustomModelError(f"config.json: kind must be 'regression' or 'classification', not {config['kind']!r}.")
    if not 0.05 <= float(config["test_fraction"]) <= 0.5:
        raise CustomModelError("config.json: test_fraction must be between 0.05 and 0.5.")
    return config


def _pandas():
    try:
        import pandas as pd
    except ImportError as error:                               # pragma: no cover - environment problem
        raise CustomModelError("pandas is not installed in this environment (run `smf doctor`).") from error
    return pd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


# --- build -------------------------------------------------------------------------------------------------

def split_by_time(frame, date_column: str, fraction: float):
    """(train, test, note). The newest `fraction` of rows (whole dates, never half a day) are the test set."""
    pd = _pandas()
    if date_column and date_column in frame.columns:
        dates = pd.to_datetime(frame[date_column], errors="coerce")
        if dates.isna().any():
            raise CustomModelError(f"{int(dates.isna().sum())} row(s) have a '{date_column}' value that is not a date. "
                                   f"Fix them or set date_column to \"\" in config.json.")
        order = dates.sort_values(kind="stable").index
        frame, dates = frame.loc[order].reset_index(drop=True), dates.loc[order].reset_index(drop=True)
        cut_index = int(len(frame) * (1 - fraction))
        if cut_index <= 0 or cut_index >= len(frame):
            raise CustomModelError("Not enough rows to make a train/test split.")
        cut_date = dates.iloc[cut_index]
        train_mask = dates < cut_date
        if not train_mask.any() or train_mask.all():
            raise CustomModelError("All rows share one date, so a time split is impossible. Add more dates.")
        return frame[train_mask], frame[~train_mask], f"split by time at {cut_date.date()}"
    cut_index = int(len(frame) * (1 - fraction))
    return (frame.iloc[:cut_index], frame.iloc[cut_index:],
            "no date column: the LAST rows of the file were used as the test set. Only honest if the file is in time order.")


def feature_columns(frame, config: dict) -> Tuple[List[str], List[str]]:
    """(numeric feature columns, columns ignored). The target, the date and drop_columns are never features."""
    skip = {config["target"], config["date_column"], *config["drop_columns"]}
    features, ignored = [], []
    for column in frame.columns:
        if column in skip:
            continue
        (features if str(frame[column].dtype) in ("int64", "float64", "int32", "float32", "bool", "Int64", "Float64") else ignored).append(column)
    return features, ignored


def leakage_suspects(frame, features: List[str], target: str) -> List[str]:
    """Features that all but equal the answer - the usual reason a score looks too good to be true."""
    suspects = []
    y = frame[target].astype(float)
    for column in features:
        x = frame[column].astype(float)
        if x.nunique() > 1 and y.nunique() > 1:
            correlation = x.corr(y)
            if correlation == correlation and abs(correlation) > 0.999:
                suspects.append(column)
    return suspects


def build(name: str) -> None:
    pd = _pandas()
    config = load_config(name)
    source = dataset_path(name)
    if not source.is_file():
        raise CustomModelError(f"Put your table at {source}\n(a CSV with a '{config['target']}' column"
                               f"{' and a ' + repr(config['date_column']) + ' column' if config['date_column'] else ''}"
                               f" plus numeric feature columns).")
    frame = pd.read_csv(source)
    if config["target"] not in frame.columns:
        raise CustomModelError(f"The table has no '{config['target']}' column. Its columns: {', '.join(map(str, frame.columns[:20]))}")
    before = len(frame)
    frame = frame.dropna(subset=[config["target"]])
    if config["kind"] == "classification" and not set(frame[config["target"]].unique()) <= {0, 1}:
        raise CustomModelError(f"kind is 'classification' so '{config['target']}' must contain only 0 and 1.")
    train, test, note = split_by_time(frame, config["date_column"], float(config["test_fraction"]))
    features, ignored = feature_columns(frame, config)
    if not features:
        raise CustomModelError("No numeric feature columns found. The model needs at least one number column besides the target.")
    suspects = leakage_suspects(frame, features, config["target"])
    out = work_dir(name) / "work"
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    info = {"generated_at": _now(), "dataset_sha256": _sha256(source), "rows_total": int(before),
            "rows_used": int(len(frame)), "rows_without_target": int(before - len(frame)),
            "train_rows": int(len(train)), "test_rows": int(len(test)), "split": note, "features": features,
            "ignored_columns": ignored, "leakage_suspects": suspects,
            "time_ordered": bool(config["date_column"] and config["date_column"] in frame.columns)}
    if info["time_ordered"]:
        dates = pd.to_datetime(frame[config["date_column"]])
        info["train_range"] = [str(pd.to_datetime(train[config["date_column"]]).min().date()), str(pd.to_datetime(train[config["date_column"]]).max().date())]
        info["test_range"] = [str(pd.to_datetime(test[config["date_column"]]).min().date()), str(dates.max().date())]
    _write_json(out / "split.json", info)
    print(f"Rows: {info['rows_used']} usable ({info['train_rows']} to learn from, {info['test_rows']} held out for testing)")
    print(f"Split: {note}")
    print(f"Features ({len(features)}): {', '.join(features[:12])}{' ...' if len(features) > 12 else ''}")
    if ignored:
        print(f"Ignored non-numeric columns: {', '.join(ignored)}")
    if info["rows_without_target"]:
        print(f"Dropped {info['rows_without_target']} row(s) with no '{config['target']}' value")
    if suspects:
        print(f"WARNING: these columns almost equal the answer and would make the score meaningless: {', '.join(suspects)}")
        print("Add them to drop_columns in config.json. The evaluate step will fail until you do.")


# --- train -------------------------------------------------------------------------------------------------

def _load_split(name: str):
    pd = _pandas()
    folder = work_dir(name) / "work"
    info_path = folder / "split.json"
    if not info_path.is_file():
        raise CustomModelError("Run the build step first (nothing found at " + str(folder) + ").")
    return pd.read_csv(folder / "train.csv"), pd.read_csv(folder / "test.csv"), json.loads(info_path.read_text(encoding="utf-8"))


def _make_model(config: dict):
    try:
        import xgboost
    except ImportError as error:                               # pragma: no cover - environment problem
        raise CustomModelError("xgboost is not installed in this environment (run `smf doctor`).") from error
    params = dict(config["model"])
    cls = xgboost.XGBClassifier if config["kind"] == "classification" else xgboost.XGBRegressor
    return cls(**params, random_state=0, n_jobs=-1, verbosity=0)


def train(name: str) -> None:
    config = load_config(name)
    train_frame, _test, info = _load_split(name)
    features = info["features"]
    model = _make_model(config)
    model.fit(train_frame[features], train_frame[config["target"]])
    candidate = work_dir(name) / "candidate"
    candidate.mkdir(parents=True, exist_ok=True)
    model.save_model(str(candidate / "model.json"))
    meta = {"name": name, "kind": config["kind"], "trained_at": _now(), "features": features, "target": config["target"],
            "train_rows": info["train_rows"], "dataset_sha256": info["dataset_sha256"], "params": config["model"],
            "ready": False}
    _write_json(candidate / "metadata.json", meta)
    print(f"Trained on {info['train_rows']} rows with {len(features)} features. Saved {candidate / 'model.json'}")


# --- evaluate ----------------------------------------------------------------------------------------------

def _regression_scores(y_true, pred, baseline_value: float) -> Dict[str, float]:
    errors = [abs(a - b) for a, b in zip(y_true, pred)]
    squares = [(a - b) ** 2 for a, b in zip(y_true, pred)]
    mean = sum(y_true) / len(y_true)
    total = sum((a - mean) ** 2 for a in y_true)
    return {"mae": sum(errors) / len(errors), "rmse": math.sqrt(sum(squares) / len(squares)),
            "r2": (1 - sum(squares) / total) if total else float("nan"),
            "baseline_mae": sum(abs(a - baseline_value) for a in y_true) / len(y_true)}


def _classification_scores(y_true, prob, base_rate: float) -> Dict[str, float]:
    eps = 1e-6
    clip = lambda p: min(max(p, eps), 1 - eps)                  # noqa: E731
    logloss = -sum(a * math.log(clip(p)) + (1 - a) * math.log(1 - clip(p)) for a, p in zip(y_true, prob)) / len(y_true)
    base_logloss = -sum(a * math.log(clip(base_rate)) + (1 - a) * math.log(1 - clip(base_rate)) for a in y_true) / len(y_true)
    scores = {"logloss": logloss, "brier": sum((p - a) ** 2 for a, p in zip(y_true, prob)) / len(y_true),
              "baseline_logloss": base_logloss}
    if len(set(y_true)) == 2:
        try:
            from sklearn.metrics import roc_auc_score
            scores["auc"] = float(roc_auc_score(y_true, prob))
        except ImportError:                                    # pragma: no cover
            pass
    return scores


def evaluate(name: str) -> int:
    config = load_config(name)
    train_frame, test_frame, info = _load_split(name)
    candidate = work_dir(name) / "candidate"
    if not (candidate / "model.json").is_file():
        raise CustomModelError("Run the train step first (no model found at " + str(candidate) + ").")
    model = _make_model(config)
    model.load_model(str(candidate / "model.json"))
    features, target = info["features"], config["target"]
    y_true = [float(v) for v in test_frame[target]]
    if config["kind"] == "classification":
        prob = [float(p) for p in model.predict_proba(test_frame[features])[:, 1]]
        base = float(train_frame[target].mean())
        scores = _classification_scores(y_true, prob, base)
        candidate_score, baseline_score, metric = scores["logloss"], scores["baseline_logloss"], "log loss"
    else:
        pred = [float(p) for p in model.predict(test_frame[features])]
        base = float(train_frame[target].mean())
        scores = _regression_scores(y_true, pred, base)
        candidate_score, baseline_score, metric = scores["mae"], scores["baseline_mae"], "MAE"

    required = float(config["improvement_required"])
    improvement = (baseline_score - candidate_score) / baseline_score if baseline_score else 0.0
    gates = [
        {"name": "enough_training_rows", "status": "pass" if info["train_rows"] >= config["min_train_rows"] else "fail",
         "rows": info["train_rows"], "needed": config["min_train_rows"]},
        {"name": "enough_test_rows", "status": "pass" if info["test_rows"] >= config["min_test_rows"] else "fail",
         "rows": info["test_rows"], "needed": config["min_test_rows"]},
        {"name": "test_data_is_newer_than_training_data", "status": "pass" if info["time_ordered"] else "deferred",
         "note": info["split"]},
        {"name": "no_feature_gives_away_the_answer", "status": "pass" if not info["leakage_suspects"] else "fail",
         "suspects": ", ".join(info["leakage_suspects"]) or "none"},
        {"name": f"beats_guess_the_average_by_{int(required * 100)}pct", "status": "pass" if improvement >= required else "fail",
         "improvement": improvement, "required": required},
    ]
    failed = [gate["name"] for gate in gates if gate["status"] == "fail"]
    report = {"generated_at": _now(), "model": name, "kind": config["kind"], "metric": metric,
              "overall_pass": not failed, "gates": gates, "failed_gates": failed,
              "scores": {"candidate": candidate_score, "guess_the_average": baseline_score},
              "metrics": scores, "row_count": info["test_rows"], "dataset_sha256": info["dataset_sha256"],
              "split": info["split"]}
    _write_json(report_path(name), report)
    print(f"{metric}: model {candidate_score:.4g} vs guess-the-average {baseline_score:.4g}  ({improvement:+.1%})")
    for gate in gates:
        print(f"  [{gate['status']:8}] {gate['name']}")
    print("PASS" if not failed else "FAIL: " + ", ".join(failed))
    return 0 if not failed else 1


# --- register ----------------------------------------------------------------------------------------------

def register(name: str) -> int:
    path = report_path(name)
    if not path.is_file():
        raise CustomModelError("Run the evaluate step first (no report found).")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report.get("overall_pass"):
        print("Not registering: the latest evaluation did not pass (" + ", ".join(report.get("failed_gates") or ["no verdict"]) + ").")
        print("Fix the data or settings and run the chain again. The candidate was kept but is NOT marked ready.")
        return 1
    meta_path = work_dir(name) / "candidate" / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update({"ready": True, "registered_at": _now(), "report_generated_at": report["generated_at"],
                 "scores": report["scores"], "dataset_sha256": report["dataset_sha256"]})
    _write_json(meta_path, meta)
    print(f"Candidate marked ready: {meta_path.parent}")
    print("It is not live anywhere. Copying it into the website/API is a separate, deliberate step.")
    return 0


def run_step(step: str, name: str) -> int:
    """Entry point used by each model's wrapper files. Plain errors, no tracebacks for fixable problems."""
    try:
        result = {"build": build, "train": train, "evaluate": evaluate, "register": register}[step](name)
        return int(result or 0)
    except CustomModelError as error:
        print(f"\n{error}")
        return 2
