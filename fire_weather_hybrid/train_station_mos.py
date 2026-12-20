"""Fit a shadow-only correction to archived Show Me Fire station forecasts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

import paths
from core.observation_qc import apply_qc
from pipeline import frozen_test
from risk_fusion.rule_uncertainty import category_vectorized, check_parity
from spatial.rule_contract import RULE_SPEC, category
from . import observations, verification
from .station_mos import (DANGER_FIELDS, DETECTOR, FIELDS, HIGH_TIERS, SCHEMA, StationMOS,
                          analog_coordinates, categories, corrected, detect, direct_tiers,
                          features, priority_mask, rule_digest, scenario_support, station_rows)
from .trees import fit_task, sha256

TRUTH = ["obs_temp", "obs_rh", "obs_wind", "obs_fm"]


def write(path, body):
    path.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_panel(root, *, start="20260401", end=None):
    raw = root / "archive/raw_data"
    metadata = json.loads((raw / "synoptic_station_metadata.json").read_text())
    offices = {s["STID"]: s.get("CWA") for s in metadata["STATION"]
               if str(s.get("MNET_ID")) == "2" and s.get("STATE") == "MO"}
    records = []
    for path in sorted((root / "archive/forecasts").glob("station_forecasts_20??????_??.json")):
        # Older archives predate the reduced fire wind field.
        day = path.stem[18:26]
        if day < start or (end and day > end):
            continue
        payload = json.loads(path.read_text())
        rows = station_rows(payload)
        if rows and rows[0]["cycle"].strftime("%Y%m%d_%H") != path.stem[18:]:
            raise ValueError(f"cycle mismatch in {path.name}")
        records.extend(rows)
    if not records:
        raise ValueError("no DailyForecast station archives")
    frame = pd.DataFrame(records)
    frame = frame[frame.station_id.isin(offices)].dropna(subset=list(FIELDS)).copy()
    if frame.empty:
        raise ValueError("no complete Missouri RAWS forecasts")
    obs = observations.load(raw, set(frame.station_id), frame.cycle.min(), frame.valid.max())
    obs = obs.rename(columns=dict(zip(
        ["observed_temp_c", "observed_rh_pct", "observed_wind_20ft_ms", "observed_fm10_pct"], TRUTH)))
    obs["valid"] = obs.observed_at.dt.round("h")
    obs["offset"] = (obs.observed_at - obs.valid).abs()
    obs = obs[obs.offset < pd.Timedelta(minutes=30)].sort_values("offset")
    obs = obs.drop_duplicates(["station_id", "valid"]).copy()
    obs["stid"] = obs.station_id
    cleaned, exclusions = [], []
    # Same 14Z to 03Z forecast window and sensor checks as the verification path.
    obs = obs[~obs.valid.dt.hour.between(4, 13)]
    for _, group in obs.groupby((obs.valid - pd.Timedelta(hours=4)).dt.date):
        good, flags = apply_qc(group)
        cleaned.append(good)
        exclusions.extend(flags)
    panel = frame.merge(pd.concat(cleaned)[["station_id", "valid", "observed_at", *TRUTH]],
                        how="left", on=["station_id", "valid"], validate="many_to_one")
    return panel, offices, len(exclusions)


def partitions(panel):
    """Keep every cycle on a day together. Never tune or calibrate on frozen weeks."""
    dates = [panel[key].dt.date for key in ("cycle", "valid", "observed_at")]
    days = set().union(*(set(s.dropna()) for s in dates))
    roles = frozen_test.roles(days, max(days))
    role = pd.concat([s.map(roles) for s in dates], axis=1)
    eligible = role.eq("train").all(axis=1)
    frozen = role.eq("test").all(axis=1)
    eligible_days = sorted(dates[0][eligible].unique())
    out = {"frozen": frozen}
    # A separate forward replay measures extrapolation beyond the fitted season.
    for name, count in (("forward", 18), ("calibration", 17), ("validation", 16)):
        if len(eligible_days) < count:
            raise ValueError("insufficient independent forecast dates")
        chosen = eligible_days[-count:]
        out[name] = eligible & dates[0].isin(chosen)
        eligible_days = [d for d in eligible_days if (chosen[0] - d).days > 2]
    if len(eligible_days) < 45:
        raise ValueError("need at least 45 fit days after reserving evaluation periods")
    out["fit"] = eligible & dates[0].isin(eligible_days)
    return out


def choose_weights(base, residual, truth):
    """Shrink toward the incumbent, preferring no correction when validation MAE ties."""
    candidates = np.arange(0., 1.01, .1)
    losses = [np.mean(abs(corrected(base, residual, w) - truth), axis=0) for w in candidates]
    return candidates[np.argmin(losses, axis=0)]


def event_counts(target, flagged):
    hits = int(np.sum(target & flagged))
    misses = int(np.sum(target & ~flagged))
    false = int(np.sum(~target & flagged))
    return {"hits": hits, "misses": misses, "false_alarms": false,
            "recall": hits / (hits + misses) if hits + misses else None,
            "precision": hits / (hits + false) if hits + false else None,
            "critical_success_index": hits / (hits + misses + false) if hits + misses else None}


def fit_detector(fit, validation, validation_center, output):
    """Estimate joint variation on fit days and set a review workload on validation only."""
    thresholds = RULE_SPEC["thresholds"]
    dry = fit[(fit.rh < thresholds["moderate_rh"]) & (fit.fuel_moisture < thresholds["low_fm"])
              & ~fit.snow.eq(True)]
    if len(dry) < 200:
        return {"status": "direct_only", "dry_samples": len(dry)}
    errors = dry[["obs_fm", "obs_rh", "obs_wind"]].to_numpy() - dry[list(DANGER_FIELDS)].to_numpy()
    errors -= np.median(errors, axis=0)
    support = scenario_support(validation, errors, category_vectorized, thresholds)
    truth = categories(validation[TRUTH].to_numpy(), category_vectorized, thresholds)
    truth[validation.snow.eq(True).to_numpy()] = 0
    baseline = categories(validation[list(FIELDS)].to_numpy(), category_vectorized, thresholds)
    direct = direct_tiers(validation, baseline, categories(validation_center, category_vectorized, thresholds))
    selected = direct.copy()
    cutoffs = np.ones(3)
    audit = {}
    # Account for higher-tier flags in the lower tiers' added false-alarm budgets.
    for k, floor, budget in ((4, .05, .00025), (3, .05, .001), (2, .15, .01)):
        event = truth >= k
        available = ~event & (direct < k)
        limit = int(budget * available.sum())
        for pct in range(round(floor * 100), 101):
            flags = (selected >= k) | (support[:, k-2] >= pct / 100)
            if np.sum(flags & available) <= limit:
                break
        cutoffs[k-2] = pct / 100
        selected[flags] = np.maximum(selected[flags], k)
        audit[RULE_SPEC["categories"][k]] = {
            "cutoff": pct / 100, "budget_fraction": budget, "added_false_alarm_limit": limit,
            "added_false_alarms": int(np.sum(flags & available)),
            "validation": event_counts(event, flags)}
    np.savez_compressed(output / "detection.npz", errors=errors, cutoffs=cutoffs)
    return {"status": DETECTOR, "dry_samples": len(dry), "tiers": audit}


def evaluate(panel, frame, model):
    center, low, high, tier, probs = model.predict(panel, selected=frame.index)
    truth = frame[TRUTH].to_numpy(float)
    base = frame[list(FIELDS)].to_numpy(float)
    actual = categories(truth, category_vectorized, RULE_SPEC["thresholds"])
    baseline = categories(base, category_vectorized, RULE_SPEC["thresholds"])
    snow = frame.snow.eq(True).to_numpy()
    actual[snow], baseline[snow] = 0, 0
    previous, review, _ = detect(frame, baseline, tier, model)
    priority = priority_mask(previous, review, tier, probs)

    def score(mask):
        if not mask.any():
            return {"samples": 0}
        metrics = {}
        for i, name in enumerate(FIELDS):
            obs = truth[mask, i]
            metrics[name] = {"baseline": verification.continuous(obs, base[mask, i]),
                             "mos": verification.continuous(obs, center[mask, i]),
                             "p10_p90_coverage": float(np.mean((low[mask, i] <= obs) & (obs <= high[mask, i])))}
        target = actual[mask]
        for label, pred in (("baseline", baseline[mask]), ("mos", tier[mask])):
            metrics[label] = {"accuracy": float(np.mean(target == pred)),
                              "category_mae": float(np.mean(abs(target - pred)))}
        for k, name in enumerate(RULE_SPEC["categories"][1:], 1):
            event = target >= k
            metrics[name] = {"events": int(event.sum()),
                             "event_days": int(frame.cycle[mask][event].dt.date.nunique()),
                             "brier": float(np.mean((probs[mask, k-1] - event)**2))}
            for label, pred in (("baseline", baseline), ("mos", tier)):
                metrics[name][label] = event_counts(event, pred[mask] >= k)
            if k in HIGH_TIERS:
                for label, pred in (("previous_review", previous), ("review", review)):
                    flags = pred[mask] >= k
                    metrics[name][label] = event_counts(event, flags)
                    metrics[name][label]["days_detected"] = int(frame.cycle[mask][event & flags].dt.date.nunique())
        metrics["elevated_review"] = metrics["Elevated"]["review"]
        metrics["elevated_priority"] = event_counts(target >= 2, priority[mask])
        available = frame.published.to_numpy()[mask]
        valid = np.isfinite(available)
        if valid.any():
            metrics["archived_category"] = {"samples": int(valid.sum()),
                                            "accuracy": float(np.mean(available[valid] == target[valid]))}
        return {"samples": len(target), **metrics}

    return {"overall": score(np.ones(len(frame), bool)),
            "dry_windy": score((truth[:, 1] < 35) & (truth[:, 2] >= 5)),
            **{f"{h:02}z": score(frame.cycle.dt.hour.to_numpy() == h) for h in (9, 12)}}


def train(root, output):
    def scalar(fm, rh, wind, missing_category=None):
        value = category(fm, rh, wind)
        return missing_category if value is None else value

    check_parity(scalar, RULE_SPEC["thresholds"])
    panel, offices, qc = build_panel(root)
    parts = partitions(panel)
    counts = panel[parts["fit"]].dropna(subset=TRUTH).groupby("station_id").size()
    stations = {s: offices[s] for s in sorted(counts[counts >= 100].index)}
    if not stations:
        raise ValueError("no sufficiently observed stations")
    frame = panel[panel.station_id.isin(stations)]
    x = features(frame, stations)
    parts = {k: frame.loc[mask].dropna(subset=TRUTH) for k, mask in parts.items()}
    if any(len(part) < 200 for part in parts.values()):
        raise ValueError("insufficient complete verification records")
    fit, validation, calibration = (parts[k] for k in ("fit", "validation", "calibration"))
    output.mkdir(parents=True, exist_ok=False)
    models = []
    for name, label in zip(FIELDS, TRUTH):
        m = fit_task(x.loc[fit.index], fit[label] - fit[name], rounds=120)
        m.save_model(output / f"{name}.json")
        models.append(m)

    def arrays(part):
        return (part[list(FIELDS)].to_numpy(float),
                np.column_stack([m.predict(x.loc[part.index]) for m in models]),
                part[TRUTH].to_numpy(float))

    validation_arrays = arrays(validation)
    weights = choose_weights(*validation_arrays)
    detector = fit_detector(fit, validation, corrected(*validation_arrays[:2], weights), output)
    base, residual, truth = arrays(calibration)
    center = corrected(base, residual, weights)
    np.savez_compressed(output / "calibration.npz", coords=analog_coordinates(center, calibration.lead),
                        errors=truth - center)
    summary = {key: {"rows": len(p), "dates": sorted(set(p.cycle.dt.strftime("%Y-%m-%d")))}
               for key, p in parts.items()}
    meta = {"schema": SCHEMA, "shadow_only": True, "fields": FIELDS, "stations": stations,
            "detector": DETECTOR if detector["status"] == DETECTOR else None,
            "features": list(x), "weights": weights.tolist(), "rule_digest": rule_digest(RULE_SPEC),
            "trained_through": calibration.observed_at.max().isoformat(),
            "checksums": {p.name: sha256(p) for p in sorted(output.iterdir())}}
    write(output / "bundle.json", meta)
    model = StationMOS(output, RULE_SPEC, category_vectorized)
    report = {"schema": SCHEMA, "shadow_only": True, "splits": summary, "calendar": frozen_test.PARAMS,
              "detector": detector,
              "qc_flags": qc, "weights": dict(zip(FIELDS, weights.tolist())),
              "baseline": "archived station weather and moisture through identical unsmoothed rules",
              "limitations": ["Historical replay only. Forecast receipt timestamps unavailable.",
                              "Historical snow flags may be absent. No green-up or map smoothing.",
                              "Station-hours from the same weather event are correlated."],
              **{k: evaluate(frame, parts[k], model) for k in ("forward", "frozen")}}
    write(output / "evaluation.json", report)
    print(output, {k: v["rows"] for k, v in summary.items()}, report["weights"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=paths.DATA_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    train(args.data_root, args.output or paths.REPO_ROOT / "data/station-mos" / stamp)
