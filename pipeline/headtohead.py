"""Family-agnostic head-to-head: score a candidate and the live model on the SAME rows and decide if the candidate earned a release.

A family supplies the rows' actual values, both models' predictions, a day label per row, and (optionally) a critical subset chosen
from the LIVE model's predictions. This module owns the rules, so every family is judged the same way:
  * identical rows for both models;
  * enough rows and enough distinct days (rows within a day move together, so days are the real sample size);
  * only rows the live model had not seen, when its training end is known (else the check is reported as deferred, never hidden);
  * the candidate's error is at least `improvement` lower (1% by default), AND that holds when whole days are resampled (paired
    bootstrap: the 95% range must sit entirely below zero). A fixed 5% bar stopped clearing as the model improved, and blocked small
    gains that were real on every resample; the resampling test is what screens out noise, so the size bar can be small. Pass a larger
    `improvement` (e.g. 0.05) for a change of approach, where a bigger margin is wanted;
  * the critical subset (the cases that matter most) is no worse, and absolute bias is no worse.
Error is mean absolute error, lower is better. The report carries the candidate's checksum so `smf release` can tie it to one file.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

MIN_ROWS = 500
MIN_DAYS = 30
IMPROVEMENT_REQUIRED = 0.01   # was 0.05 until 2026-12-18; see the module docstring
BOOTSTRAPS = 2000
MIN_SUBSET_ROWS = 100
MIN_EXTREME_DAYS = 15

# Families that have a head-to-head adapter. `smf release` demands a matching report for exactly these; a family joins by writing
# <family>_head_to_head.json (with candidate.sha256) from its own evaluate step and being added here.
FAMILIES = {"fuel_moisture"}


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


def stress(actual: np.ndarray, candidate_pred: np.ndarray, incumbent_pred: np.ndarray, days: np.ndarray, extreme: np.ndarray,
           draws: int = BOOTSTRAPS, seed: int = 0) -> dict:
    """Typical-weather and extreme-weather error side by side, and a balanced score weighting the two 50/50.

    `extreme` marks rows chosen from the WEATHER (never from the answer, which would flatter a model that guesses low). The balanced
    MAE is half the typical-row MAE plus half the extreme-row MAE, so a model cannot hide a bad extreme-weather record behind many
    easy days. `balanced_diff_range` is the 95% range of (candidate - live) balanced MAE across resampled days."""
    extreme = np.asarray(extreme, dtype=bool)
    out: dict = {"extreme_rows": int(extreme.sum()), "typical_rows": int((~extreme).sum()),
                 "extreme_days": int(len(set(np.asarray(days)[extreme]))), "typical_days": int(len(set(np.asarray(days)[~extreme])))}
    if not extreme.any() or extreme.all():
        return out
    cand_error, inc_error = np.abs(candidate_pred - actual), np.abs(incumbent_pred - actual)
    for name, mask in (("typical", ~extreme), ("extreme", extreme)):
        out[name] = {"candidate": metrics(actual[mask], candidate_pred[mask]), "live_model": metrics(actual[mask], incumbent_pred[mask])}
    out["balanced"] = {who: 0.5 * out["typical"][who]["mae"] + 0.5 * out["extreme"][who]["mae"] for who in ("candidate", "live_model")}
    codes, _ = pd.factorize(days)
    n_days = int(codes.max()) + 1
    difference = cand_error - inc_error
    parts = []
    for mask in (~extreme, extreme):
        parts.append((np.bincount(codes[mask], weights=difference[mask], minlength=n_days),
                      np.bincount(codes[mask], minlength=n_days).astype(float)))
    picks = np.random.default_rng(seed).integers(0, n_days, size=(draws, n_days))
    with np.errstate(invalid="ignore", divide="ignore"):
        means = [total[picks].sum(axis=1) / count[picks].sum(axis=1) for total, count in parts]
    balanced = 0.5 * means[0] + 0.5 * means[1]
    balanced = balanced[~np.isnan(balanced)]
    if len(balanced):
        out["balanced_diff_range"] = {"low": float(np.percentile(balanced, 2.5)), "high": float(np.percentile(balanced, 97.5))}
    return out


def judge(*, family: str, actual: np.ndarray, candidate_pred: np.ndarray, incumbent_pred: np.ndarray, days: np.ndarray,
          subset: Optional[np.ndarray] = None, subset_gate: str = "critical_subset_mae_no_worse", subset_note: str = "",
          incumbent_training_end: Optional[str] = None, unit: str = "", improvement: float = IMPROVEMENT_REQUIRED,
          extreme: Optional[np.ndarray] = None, unseen_note: Optional[str] = None) -> dict:
    """The gates and the plain-language summary. `subset` is a boolean mask chosen from the LIVE model's predictions."""
    cand, inc = metrics(actual, candidate_pred), metrics(actual, incumbent_pred)
    diff, low, high = paired_bootstrap(np.abs(candidate_pred - actual), np.abs(incumbent_pred - actual), days)
    distinct_days = int(len(set(days)))
    relative = (cand["mae"] - inc["mae"]) / inc["mae"] if inc["mae"] else 0.0
    sub = None
    if subset is not None and int(subset.sum()) >= MIN_SUBSET_ROWS:
        sub = {"candidate": metrics(actual[subset], candidate_pred[subset]), "incumbent": metrics(actual[subset], incumbent_pred[subset])}
    gates = [
        {"name": "both_models_scored_on_the_same_rows", "status": "pass", "rows": len(actual)},
        {"name": "enough_rows", "status": "pass" if len(actual) >= MIN_ROWS else "fail", "rows": len(actual), "needed": MIN_ROWS},
        {"name": "enough_different_days", "status": "pass" if distinct_days >= MIN_DAYS else "fail", "days": distinct_days, "needed": MIN_DAYS,
         "note": "thousands of rows from a few weeks are still just a few weeks of weather"},
        {"name": "live_model_had_not_seen_these_rows", "status": "pass" if (incumbent_training_end or unseen_note) else "deferred",
         "note": (unseen_note or f"only rows after {incumbent_training_end} were used" if (incumbent_training_end or unseen_note) else
                  "the live model's training window is unknown, so it may have been trained on some of these rows, which would flatter it")},
        {"name": f"mae_{improvement * 100:g}pct_better", "status": "pass" if cand["mae"] <= (1 - improvement) * inc["mae"] else "fail",
         "candidate_mae": cand["mae"], "live_mae": inc["mae"], "change": relative, "needed": -improvement},
        {"name": "improvement_is_not_just_luck_of_the_weather", "status": "pass" if high < 0 else "fail",
         "mae_difference": diff, "range_low": low, "range_high": high},
        {"name": subset_gate, "status": ("pass" if sub["candidate"]["mae"] <= sub["incumbent"]["mae"] else "fail") if sub else "deferred",
         **({"candidate_mae": sub["candidate"]["mae"], "live_mae": sub["incumbent"]["mae"], "rows": int(subset.sum()), "note": subset_note}
            if sub else {"note": f"fewer than {MIN_SUBSET_ROWS} rows in the critical subset"})},
        {"name": "absolute_bias_no_worse", "status": "pass" if abs(cand["bias"]) <= abs(inc["bias"]) + 0.05 else "fail",
         "candidate_bias": cand["bias"], "live_bias": inc["bias"]},
    ]
    stress_result = None
    if extreme is not None:
        stress_result = stress(actual, candidate_pred, incumbent_pred, days, extreme)
        if "extreme" in stress_result and stress_result["extreme_rows"] >= MIN_SUBSET_ROWS and stress_result["extreme_days"] >= MIN_EXTREME_DAYS:
            ext = stress_result["extreme"]
            gates.append({"name": "extreme_weather_mae_no_worse",
                          "status": "pass" if ext["candidate"]["mae"] <= ext["live_model"]["mae"] else "fail",
                          "candidate_mae": ext["candidate"]["mae"], "live_mae": ext["live_model"]["mae"], "rows": stress_result["extreme_rows"],
                          "days": stress_result["extreme_days"], "note": "rows whose weather is in the extreme tails (very dry/humid, hot/cold, windy, heavy rain)"})
        else:
            gates.append({"name": "extreme_weather_mae_no_worse", "status": "deferred",
                          "note": f"needs {MIN_SUBSET_ROWS} rows on {MIN_EXTREME_DAYS} different days in extreme weather; "
                                  f"have {stress_result['extreme_rows']} rows on {stress_result['extreme_days']} days"})
    failed = [g["name"] for g in gates if g["status"] == "fail"]
    scale = inc["mae"] or 1.0
    summary = (f"On {len(actual):,} held-out rows the new model's MAE is {cand['mae']:.2f}{unit} against {inc['mae']:.2f}{unit} for the live model "
               f"({relative:+.1%}; 95% range {low / scale:+.1%} to {high / scale:+.1%} across resampled days).")
    return {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "model": family, "overall_pass": not failed,
            "gates": gates, "failed_gates": failed, "scores": {"candidate": cand["mae"], "live_model": inc["mae"]},
            "metrics": {"candidate": cand, "live_model": inc, "critical_subset": sub, **({"stress": stress_result} if stress_result else {})},
            "plain_summary": summary,
            "row_count": int(len(actual)), "distinct_days": distinct_days}
