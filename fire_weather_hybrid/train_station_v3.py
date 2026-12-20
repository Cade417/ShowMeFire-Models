"""Train NEXGEN-FIREWX V3 historical moisture and severe-weather review classifiers."""
from __future__ import annotations

import argparse
import hashlib
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor
from scipy.spatial import cKDTree
from types import SimpleNamespace

import paths
from pipeline import frozen_test
from risk_fusion.rule_uncertainty import category_vectorized
from spatial.rule_contract import RULE_SPEC
from .station_mos import (BOUNDS, FIELDS, RISK_SCHEMA, StationMOS, analog_coordinates, categories, detect,
                          historical_analog_support, historical_moisture_features, learned_review,
                          risk_features, risk_scores)
from .train_station_mos import TRUTH, build_panel, event_counts, partitions, write
from .trees import sha256

THRESHOLDS = RULE_SPEC["thresholds"]
CHALLENGE = date(2025, 3, 14)


def history_frame(data):
    frame = data.rename(columns={"stid": "station_id", "cycle_utc": "cycle", "valid_utc": "valid",
                                 "lead_hours": "lead", "hrrr_temp_c": "temp_c", "hrrr_rh_pct": "rh",
                                 "hrrr_estimated_fire_wind_ms": "wind_speed_ms", "lag_fm10_pct": "fuel_moisture"}).copy()
    frame["rain_mm"] = frame.forecast_rain_mm
    ordered = frame.sort_values(["station_id", "cycle", "lead"])
    by = ordered.groupby(["station_id", "cycle"])
    diff = by[["rain_mm", "lead"]].diff()
    frame["rain_rate"] = (diff.rain_mm / diff.lead).where(diff.rain_mm >= 0)
    first = by.cumcount().eq(0)
    frame.loc[first[first].index, "rain_rate"] = frame.rain_mm / frame.lead
    frame["snow"] = None
    frame["published"] = np.nan
    return frame


def history_split(frame, modern):
    """Keep the existing frozen calendar and reserve full validation weeks."""
    days = set(frame.cycle.dt.date) | set(frame.valid.dt.date)
    days |= set(frame.observed_at.dropna().dt.date)
    roles = frozen_test.roles(days, max(days))
    by_time = pd.concat([frame[name].dt.date.map(roles) for name in ("cycle", "valid", "observed_at")], axis=1)
    eligible = by_time.eq("train").all(axis=1)
    days = frame.cycle.dt.date
    blocks = days.map(frozen_test.block_start)
    val_blocks = {b for b in set(blocks[eligible]) if int(hashlib.sha256(f"v3-validation:{b}".encode()).hexdigest(), 16) % 5 == 0}
    cal_blocks = {b for b in set(blocks[eligible]) - val_blocks
                  if int(hashlib.sha256(f"v3-calibration:{b}".encode()).hexdigest(), 16) % 5 == 0}
    exclusion = set()
    for block in val_blocks | cal_blocks:
        exclusion.update(block + timedelta(days=i) for i in range(-2, 9))
    challenge = days.eq(CHALLENGE)
    near_challenge = days.map(lambda d: abs((d - CHALLENGE).days) <= 2)
    # Older historical source dates overlapping the modern reserved periods
    # cannot contribute training evidence.
    modern_blocked = set(modern["forward"].cycle.dt.date) | set(modern["frozen"].cycle.dt.date)
    modern_blocked |= set(modern["validation"].cycle.dt.date) | set(modern["calibration"].cycle.dt.date)
    blocked = days.isin(modern_blocked)
    return {
        "fit": eligible & ~days.isin(exclusion) & ~near_challenge & ~blocked,
        "validation": eligible & blocks.isin(val_blocks) & ~near_challenge & ~blocked,
        "calibration": eligible & blocks.isin(cal_blocks) & ~near_challenge & ~blocked,
        "frozen": by_time.eq("test").all(axis=1) & ~challenge,
        "challenge": challenge,
    }


def fit_moisture(history, split, output):
    x = historical_moisture_features(history)
    observed = history.obs_fm.to_numpy(float)
    lag = history.fuel_moisture.to_numpy(float)
    fit = split["fit"] & np.isfinite(observed) & np.isfinite(lag)
    val = split["validation"] & np.isfinite(observed) & np.isfinite(lag)
    model = XGBRegressor(n_estimators=220, max_depth=5, learning_rate=.04, subsample=.85,
                         colsample_bytree=.9, n_jobs=4, random_state=31, tree_method="hist",
                         objective="reg:squarederror")
    model.fit(x.loc[fit], (observed-lag)[fit])
    residual = model.predict(x)
    candidates = np.linspace(0, 1, 11)
    weight = min(candidates, key=lambda w: np.mean(abs(np.clip(lag[val]+w*residual[val], 0, 60)-observed[val])))
    prediction = np.clip(lag+weight*residual, 0, 60)
    model.save_model(output / "historical_moisture.json")
    report = {}
    for key, mask in split.items():
        valid = mask & np.isfinite(observed)
        report[key] = {"rows": int(valid.sum()), "lag_mae": float(np.mean(abs(observed[valid]-lag[valid]))),
                       "model_mae": float(np.mean(abs(observed[valid]-prediction[valid])))}
    return prediction, {"weight": float(weight), "feature_order": list(x), "metrics": report}


def fit_historical_weather(history, split, output):
    """Fit weather corrections on raw archived HRRR, independently of modern MOS."""
    x = risk_features(history)
    center = history[list(FIELDS)].to_numpy(float).copy()
    weights = {}
    for i, name in enumerate(FIELDS[:3]):
        obs = history[TRUTH[i]].to_numpy(float)
        base = center[:, i].copy()
        fit = split["fit"] & np.isfinite(obs)
        val = split["validation"] & np.isfinite(obs)
        model = XGBRegressor(n_estimators=160, max_depth=4, learning_rate=.04, subsample=.85,
                             colsample_bytree=.9, n_jobs=4, random_state=40+i, tree_method="hist")
        model.fit(x.loc[fit], (obs-base)[fit])
        delta = model.predict(x)
        weight = min(np.linspace(0, 1, 11), key=lambda w: np.mean(abs(base[val]+w*delta[val]-obs[val])))
        center[:, i] = np.clip(base+weight*delta, *BOUNDS[i])
        model.save_model(output / f"historical_weather_{name}.json")
        weights[name] = float(weight)
    return center, weights


def actual(frame):
    target = categories(frame[TRUTH].to_numpy(float), category_vectorized, THRESHOLDS)
    target[frame.snow.eq(True).to_numpy()] = 0
    return target


def prior_predictions(frame, full, incumbent):
    base = categories(frame[list(FIELDS)].to_numpy(float), category_vectorized, THRESHOLDS)
    center = frame[list(FIELDS)].to_numpy(float).copy()
    supported = frame.station_id.isin(incumbent.stations).to_numpy()
    if supported.any():
        full_supported = full[full.station_id.isin(incumbent.stations)]
        center[supported] = incumbent.predict(full_supported, selected=frame.index[supported])[0]
    tier = categories(center, category_vectorized, THRESHOLDS)
    direct, review, _ = detect(frame, base, tier, incumbent)
    return base, center, tier, direct, review


def choose_cutoffs(target, direct, previous, scores, analogs):
    """Choose classifier and analog cutoffs on validation with a recall-weighted F2 score."""
    cutoffs = np.ones(2)
    analog_cutoffs = np.array([1., 1., .02])
    # Severe review first, so the Elevated decision includes higher-tier flags.
    for index, level in ((1, 3), (0, 2)):
        def objective(cut, analog_cut):
            trial = cutoffs.copy()
            trial[index] = cut
            analog_trial = analog_cutoffs.copy()
            analog_trial[index] = analog_cut
            counts = event_counts(target >= level, learned_review(direct, previous, scores, trial, analogs, analog_trial) >= level)
            hits, misses, false = counts["hits"], counts["misses"], counts["false_alarms"]
            denominator = 5*hits + 4*misses + false
            return (5*hits/denominator if denominator else 0, -false, cut, analog_cut)
        candidates = [(a, b) for a in np.r_[np.arange(.05, 1., .05), 1.]
                      for b in np.r_[np.arange(.025, .525, .025), .75, 1.]]
        cutoffs[index], analog_cutoffs[index] = max(candidates, key=lambda pair: objective(*pair))
    return cutoffs, analog_cutoffs


def score(frame, center, tier, direct, before, after):
    truth = actual(frame)
    valid = truth >= 0
    out = {"rows": int(valid.sum()), "event_dates": {},
           "weather_mae": {field: float(np.mean(abs(center[valid, i]-frame[TRUTH[i]].to_numpy()[valid])))
                           for i, field in enumerate(FIELDS)},
           "category_accuracy": float(np.mean(tier[valid] == truth[valid]))}
    for level in (2, 3, 4):
        name = RULE_SPEC["categories"][level]
        target = truth[valid] >= level
        out[name] = {key: event_counts(target, prediction[valid] >= level)
                     for key, prediction in (("direct", direct), ("v2_review", before), ("v3_review", after))}
        out["event_dates"][name] = int(frame.cycle[valid][target].dt.date.nunique())
    return out


def train(root, historical, previous, output):
    history = history_frame(pd.read_parquet(historical))
    modern, _, qc = build_panel(root)
    original = partitions(modern)
    modern_parts = {key: modern.loc[mask].dropna(subset=TRUTH) for key, mask in original.items()}
    history_parts = history_split(history, modern_parts)
    output.mkdir(parents=True, exist_ok=False)
    incumbent = StationMOS(previous, RULE_SPEC, category_vectorized)
    # Preserve the proven modern weather corrections and prior scenario bank.
    for name in incumbent.meta["checksums"]:
        shutil.copyfile(previous / name, output / name)
    fm_prediction, fm_report = fit_moisture(history, history_parts, output)
    historical_center, historical_weights = fit_historical_weather(history, history_parts, output)
    historical_center[:, 3] = fm_prediction
    history["v3_fm10_pct"] = fm_prediction
    history["v3_split"] = "excluded"
    for key, mask in history_parts.items():
        history.loc[mask, "v3_split"] = key
    history[["station_id", "cycle", "valid", "lead", "selection", "fuel_moisture", "v3_fm10_pct",
             "obs_fm", "v3_split", "initial_fm10_pct", "rain_mm", "rain_unknown"]].to_parquet(
                 output / "historical-moisture-forecasts.parquet", index=False)
    history_labeled = history.dropna(subset=TRUTH)
    train_history = history_labeled.loc[history_parts["fit"]]
    fit_frame = pd.concat([train_history, modern_parts["fit"]], ignore_index=True)
    x = risk_features(fit_frame)
    target = actual(fit_frame)
    models = []
    for k, label in ((2, "elevated"), (3, "critical")):
        event = target >= k
        if event.sum() < 20:
            raise RuntimeError(f"insufficient training examples for {label}")
        # Moderate inverse-frequency weighting preserves the negative cases.
        pos_weight = min(25., np.sqrt((~event).sum()/event.sum()))
        model = XGBClassifier(n_estimators=190, max_depth=4, learning_rate=.04, subsample=.85,
                              colsample_bytree=.9, n_jobs=4, random_state=42,
                              tree_method="hist", objective="binary:logistic", scale_pos_weight=pos_weight)
        model.fit(x, event.astype(int))
        model.save_model(output / f"risk_{label}.json")
        models.append(model)
        print(label, int(event.sum()), "positive labels", flush=True)
    print("Scoring validation dates", flush=True)
    calibration_history = history_labeled.loc[history_parts["calibration"]]
    calibration_modern = modern_parts["calibration"]
    _, modern_center, _, _, _ = prior_predictions(calibration_modern, modern, incumbent)
    calibration_center = np.concatenate([historical_center[calibration_history.index], modern_center])
    calibration_frame = pd.concat([calibration_history, calibration_modern], ignore_index=True)
    calibration_errors = calibration_frame[TRUTH].to_numpy() - calibration_center
    coords = analog_coordinates(calibration_center, calibration_frame.lead)
    np.savez_compressed(output / "risk_analogs.npz", coords=coords, errors=calibration_errors)
    bank = SimpleNamespace(risk_tree=cKDTree(coords), risk_errors=calibration_errors,
                           categorize=category_vectorized, thresholds=THRESHOLDS)
    validation = []
    for data, full, historical_data in ((history_labeled.loc[history_parts["validation"]], history, True),
                                         (modern_parts["validation"], modern, False)):
        _, center, _, direct, before = prior_predictions(data, full, incumbent)
        if historical_data:
            center = historical_center[data.index]
            direct = np.maximum(direct, categories(center, category_vectorized, THRESHOLDS))
        analogs = historical_analog_support(data, center, bank)
        validation.append((actual(data), direct, before, risk_scores(data, models), analogs))
    cutoffs, analog_cutoffs = choose_cutoffs(*(np.concatenate(v) for v in zip(*validation)))
    meta = dict(incumbent.meta)
    meta.update(model_name="NEXGEN-FIREWX", model_version="3", risk_schema=RISK_SCHEMA,
                risk_cutoffs=cutoffs.tolist(), historical_moisture=fm_report["weight"],
                historical_moisture_features=fm_report["feature_order"], historical_weather_weights=historical_weights,
                risk_analog_cutoffs=analog_cutoffs.tolist())
    for name in ("historical_moisture.json", "risk_elevated.json", "risk_critical.json", "risk_analogs.npz",
                 *(f"historical_weather_{name}.json" for name in FIELDS[:3])):
        meta["checksums"][name] = sha256(output / name)
    write(output / "bundle.json", meta)
    report = {"model_name": "NEXGEN-FIREWX", "model_version": "3",
              "historical_moisture": fm_report, "risk_cutoffs": cutoffs.tolist(),
              "risk_analog_cutoffs": analog_cutoffs.tolist(), "historical_weather_weights": historical_weights,
              "calibration_rows": len(calibration_frame), "modern_qc_flags": qc,
              "fit_rows": {"historical": len(train_history), "modern": len(modern_parts["fit"])},
              "historical_split": {key: {"rows": int(mask.sum()), "days": int(history.cycle[mask].dt.date.nunique())}
                                   for key, mask in history_parts.items()},
              "limitations": ["Historical moisture is a reconstruction using forecast weather.",
                              "Targeted days were selected by observed severity.",
                              "The single Extreme event is a separate known challenge case.",
                              "Classifier scores are not calibrated probabilities.", "Historical receipt timestamps unavailable."]}
    for name, data, full in (
        ("historical_frozen", history_labeled.loc[history_parts["frozen"]], history),
        ("historical_challenge", history_labeled.loc[history_parts["challenge"]], history),
        ("modern_frozen", modern_parts["frozen"], modern),
        ("modern_forward", modern_parts["forward"], modern),
    ):
        print("Scoring", name, len(data), flush=True)
        _, old_center, old_tier, direct, before = prior_predictions(data, full, incumbent)
        historical_data = name.startswith("historical")
        center = historical_center[data.index] if historical_data else old_center
        tier = categories(center, category_vectorized, THRESHOLDS) if historical_data else old_tier
        new_direct = np.maximum(direct, tier)
        after = learned_review(new_direct, before, risk_scores(data, models), cutoffs,
                               historical_analog_support(data, center, bank), analog_cutoffs)
        after[data.snow.eq(True).to_numpy()] = 0
        report[name] = score(data, center, tier, direct, before, after)
        report[name]["v2_weather_mae"] = score(data, old_center, old_tier, direct, before, before)["weather_mae"]
    write(output / "evaluation.json", report)
    print("V3 candidate", output, "review thresholds", cutoffs, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=paths.DATA_ROOT)
    args = parser.parse_args()
    train(args.data_root, args.historical, args.previous, args.output)
