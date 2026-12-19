"""Fit and honestly score the fire_escape model: P(final size >= threshold | a wildfire started here today).

    python -m fire_escape.train

Evaluation is by whole years, never by random rows: fires on the same day share their weather, so a random
split would leak the answer. Three views, all in the report:

- holdout: fit on years up to TRAIN_END, pick the number of trees and the probability calibration on the
  VALID years, score once on the TEST years (the most recent, like real use).
- year-block cross-validation: every fire is scored by a model that never saw its block of years.
- baselines on the same rows: the month's historical rate, and one-variable logistic fits on the physical
  index (PFDI flame length), on NFDRS ERC and on NFDRS burning index. The model has to beat these to be
  worth having.

The bundle written for use is refit on every year with the tree count found on the holdout, and calibrated
on the cross-validation predictions (so the calibration never saw its own model's training rows).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paths
from fire_escape import features as ft

VERSION = "fire-escape-1.0.0"
# Acres. 10 is NWCG size class C and up (past what one engine holds); 100 is class D and up, a large fire in Missouri.
THRESHOLDS = {"escape_10ac": 10.0, "escape_100ac": 100.0}
TRAIN_END, VALID_YEARS, TEST_YEARS = 2012, (2013, 2014, 2015, 2016), (2017, 2018, 2019, 2020)
CV_BLOCK_YEARS = 5
PARAMS = {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist", "max_depth": 3,
          "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 20,
          "reg_lambda": 5.0, "seed": 811}
MAX_TREES, EARLY_STOP = 3000, 150
BASELINE_COLUMNS = {"pfdi_only": "pfdi_flame_ft", "erc_only": "erc_prev", "burning_index_only": "bi"}


def _matrix(frame: pd.DataFrame, names, label=None) -> xgb.DMatrix:
    return xgb.DMatrix(frame[list(names)].to_numpy(dtype="float32"), label=label, feature_names=list(names))


def _params(names) -> dict:
    signs = dict(zip(ft.FEATURES, ft.MONOTONE))
    return {**PARAMS, "monotone_constraints": "(" + ",".join(str(signs[name]) for name in names) + ")"}


def fit(train: pd.DataFrame, target: str, names, trees: int | None = None, valid: pd.DataFrame | None = None):
    """Boosted trees under the monotone constraints. With `valid`, stops early and returns the best tree count."""
    dtrain = _matrix(train, names, train[target].to_numpy())
    if valid is None:
        return xgb.train(_params(names), dtrain, num_boost_round=trees), trees
    booster = xgb.train(_params(names), dtrain, num_boost_round=MAX_TREES,
                        evals=[(_matrix(valid, names, valid[target].to_numpy()), "valid")],
                        early_stopping_rounds=EARLY_STOP, verbose_eval=False)
    return booster, booster.best_iteration + 1


def raw_score(booster, frame: pd.DataFrame, names, trees: int) -> np.ndarray:
    """Log-odds before calibration."""
    return booster.predict(_matrix(frame, names), iteration_range=(0, trees), output_margin=True)


def platt_fit(score: np.ndarray, label: np.ndarray) -> tuple[float, float]:
    """Platt (1999): p = sigmoid(a x score + b), fitted on rows the model did not train on."""
    model = LogisticRegression(C=1e6, max_iter=1000).fit(score.reshape(-1, 1), label)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def platt_apply(score: np.ndarray, calibration: tuple[float, float]) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(calibration[0] * score + calibration[1])))


def metrics(label: np.ndarray, probability: np.ndarray, reference_rate) -> dict:
    """Discrimination (AUC, average precision), accuracy of the probabilities (Brier skill against
    `reference_rate`, a constant or per-row rate), and what the top tenth of days catches."""
    label = np.asarray(label, dtype=float)
    reference = np.broadcast_to(np.asarray(reference_rate, dtype=float), label.shape)
    out = {"n": int(label.size), "events": int(label.sum()), "rate": float(label.mean())}
    if 0 < label.sum() < label.size:
        brier, brier_ref = brier_score_loss(label, probability), brier_score_loss(label, reference)
        top = probability >= np.quantile(probability, 0.9)
        out.update({"auc": float(roc_auc_score(label, probability)),
                    "average_precision": float(average_precision_score(label, probability)),
                    "brier": float(brier), "brier_skill": float(1.0 - brier / brier_ref),
                    "top_decile_rate": float(label[top].mean()), "top_decile_capture": float(label[top].sum() / label.sum()),
                    "mean_probability": float(np.mean(probability))})
    return out


def reliability(label: np.ndarray, probability: np.ndarray, bins: int = 8) -> list[dict]:
    """Forecast probability against what happened, in equal-count bins."""
    order = np.argsort(probability)
    return [{"n": int(len(chunk)), "forecast": float(probability[chunk].mean()), "observed": float(label[chunk].mean())}
            for chunk in np.array_split(order, bins) if len(chunk)]


def monthly_rate(train: pd.DataFrame, target: str, rows: pd.DataFrame) -> np.ndarray:
    """Baseline: the share of that calendar month's fires that escaped, in the training years."""
    by_month = train.groupby("month")[target].mean()
    return rows["month"].map(by_month).fillna(train[target].mean()).to_numpy()


def one_variable(train: pd.DataFrame, target: str, rows: pd.DataFrame, column: str) -> np.ndarray:
    """Baseline: logistic regression on a single index."""
    known = train[column].notna()
    model = LogisticRegression(max_iter=1000).fit(train.loc[known, [column]], train.loc[known, target])
    return model.predict_proba(rows[[column]].fillna(train[column].median()))[:, 1]


def year_blocks(years) -> list[tuple[int, ...]]:
    years = sorted(set(int(y) for y in years))
    return [tuple(years[i:i + CV_BLOCK_YEARS]) for i in range(0, len(years), CV_BLOCK_YEARS)]


def evaluate_target(frame: pd.DataFrame, target: str, names=ft.FEATURES) -> tuple[dict, xgb.Booster, int, tuple[float, float]]:
    train = frame[frame.year <= TRAIN_END]
    valid = frame[frame.year.isin(VALID_YEARS)]
    test = frame[frame.year.isin(TEST_YEARS)]
    fitted = pd.concat([train, valid])
    report: dict = {"threshold_acres": THRESHOLDS[target], "holdout": {}, "cross_validation": {}}

    # --- holdout ---
    variants = [("model", tuple(names))]
    if set(ft.WEATHER_ONLY_FEATURES) < set(names):
        variants.append(("model_weather_only", ft.WEATHER_ONLY_FEATURES))
    for label, columns in variants:
        booster, trees = fit(train, target, columns, valid=valid)
        calibration = platt_fit(raw_score(booster, valid, columns, trees), valid[target].to_numpy())
        probability = platt_apply(raw_score(booster, test, columns, trees), calibration)
        report["holdout"][label] = {**metrics(test[target].to_numpy(), probability, fitted[target].mean()), "trees": trees}
        if label == "model":
            best_trees = trees
            report["holdout"]["reliability"] = reliability(test[target].to_numpy(), probability)
            by_month = test.assign(p=probability).groupby("month").agg(n=(target, "size"), observed=(target, "mean"), forecast=("p", "mean"))
            report["holdout"]["by_month"] = by_month.round(4).reset_index().to_dict("records")
    truth = test[target].to_numpy()
    report["holdout"]["monthly_rate"] = metrics(truth, monthly_rate(fitted, target, test), fitted[target].mean())
    for label, column in BASELINE_COLUMNS.items():
        report["holdout"][label] = metrics(truth, one_variable(fitted, target, test, column), fitted[target].mean())
    report["holdout"]["years"] = {"train": [int(train.year.min()), TRAIN_END], "valid": list(VALID_YEARS), "test": list(TEST_YEARS)}

    # --- year-block cross-validation, tree count fixed from the holdout ---
    out_of_fold = np.full(len(frame), np.nan)
    climatology = np.full(len(frame), np.nan)
    baselines = {label: np.full(len(frame), np.nan) for label in BASELINE_COLUMNS}
    position = np.arange(len(frame))
    for block in year_blocks(frame.year):
        held = frame.year.isin(block).to_numpy()
        rest = frame[~held]
        booster, _ = fit(rest, target, names, trees=best_trees)
        out_of_fold[position[held]] = raw_score(booster, frame[held], names, best_trees)
        climatology[position[held]] = monthly_rate(rest, target, frame[held])
        for label, column in BASELINE_COLUMNS.items():
            baselines[label][position[held]] = one_variable(rest, target, frame[held], column)
    truth = frame[target].to_numpy()
    calibration = platt_fit(out_of_fold, truth)
    probability = platt_apply(out_of_fold, calibration)
    rate = float(truth.mean())
    report["cross_validation"] = {
        "blocks": [list(block) for block in year_blocks(frame.year)],
        "model": metrics(truth, probability, rate),
        "monthly_rate": metrics(truth, climatology, rate),
        **{label: metrics(truth, values, rate) for label, values in baselines.items()},
        "model_auc_by_block": {f"{block[0]}-{block[-1]}": metrics(truth[frame.year.isin(block)], probability[frame.year.isin(block)], rate).get("auc")
                               for block in year_blocks(frame.year)},
        "reliability": reliability(truth, probability),
    }

    # --- the model that ships: every year ---
    final, _ = fit(frame, target, names, trees=best_trees)
    gain = final.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    report["feature_share_of_gain"] = {name: round(gain.get(name, 0.0) / total, 4) for name in sorted(names, key=lambda n: -gain.get(n, 0.0))}
    return report, final, best_trees, calibration


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(dataset: Path, candidate_dir: Path, report_path: Path, names=ft.FEATURES) -> dict:
    frame = pd.read_parquet(dataset).sort_values("date").reset_index(drop=True)
    for target, acres in THRESHOLDS.items():
        frame[target] = (frame["acres"] >= acres).astype(int)
    candidate_dir.mkdir(parents=True, exist_ok=True)
    report = {"version": VERSION, "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "dataset": {"path": str(dataset), "sha256": _sha256(dataset), "fires": int(len(frame)),
                          "years": [int(frame.year.min()), int(frame.year.max())]},
              "targets": {}}
    signs = dict(zip(ft.FEATURES, ft.MONOTONE))
    bundle = {"version": VERSION, "features": list(names), "monotone": [signs[name] for name in names], "targets": {},
              "advisory_only": True, "dataset_sha256": report["dataset"]["sha256"]}
    for target in THRESHOLDS:
        target_report, booster, trees, calibration = evaluate_target(frame, target, names)
        report["targets"][target] = target_report
        model_file = candidate_dir / f"{target}.json"
        booster.save_model(model_file)
        bundle["targets"][target] = {"model": model_file.name, "sha256": _sha256(model_file), "trees": trees,
                                     "threshold_acres": THRESHOLDS[target], "platt": list(calibration)}
    (candidate_dir / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", type=Path, default=paths.FIRE_ESCAPE_DATASET)
    parser.add_argument("--out", type=Path, default=paths.FIRE_ESCAPE_CANDIDATE_DIR)
    parser.add_argument("--report", type=Path, default=paths.FIRE_ESCAPE_REPORT)
    parser.add_argument("--weather-only", action="store_true",
                        help="leave out the fuel-map features (the county-day model: see county_days.py)")
    args = parser.parse_args()
    report = run(args.dataset, args.out, args.report, ft.WEATHER_ONLY_FEATURES if args.weather_only else ft.FEATURES)
    for target, body in report["targets"].items():
        print(target)
        for view in ("holdout", "cross_validation"):
            for name, row in body[view].items():
                if isinstance(row, dict) and "auc" in row:
                    print(f"  {view:16} {name:20} AUC {row['auc']:.3f}  AP {row['average_precision']:.3f}  "
                          f"Brier skill {row['brier_skill']:+.3f}  top-decile capture {row['top_decile_capture']:.2f}  (n={row['n']}, events={row['events']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
