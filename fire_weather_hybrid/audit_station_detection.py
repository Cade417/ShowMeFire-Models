"""Audit a fixed station detector without fitting or changing any forecast artifacts."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import paths
from risk_fusion.rule_uncertainty import category_vectorized
from spatial.rule_contract import RULE_SPEC
from .station_mos import (FIELDS, HIGH_TIERS, MPS_TO_KNOTS, StationMOS, categories,
                          detect, utc)
from .train_station_mos import TRUTH, build_panel, event_counts, write
from .trees import sha256


def summarize(frame, model, *, wind_factor=1., raw_only=False):
    """Feed original forecasts through the exactly same detector used by the API."""
    frame = frame.copy()
    frame["wind_speed_ms"] *= wind_factor
    base = categories(frame[list(FIELDS)].to_numpy(), model.categorize, model.thresholds)
    tier = np.full(len(frame), -1, int)
    fitted = frame.station_id.isin(model.stations).to_numpy()
    if not raw_only and fitted.any():
        tier[fitted] = model.predict(frame[fitted])[3]
    direct, review, _ = detect(frame, base, tier, model)
    target = categories(frame[TRUTH].to_numpy(), model.categorize, model.thresholds)
    # Omit snow-suppressed rows here. A forecast snow mask is not an observation.
    valid = (target >= 0) & ~frame.snow.eq(True).to_numpy()
    out = {"rows": int(valid.sum()), "omitted": int((~valid).sum()),
           "stations": sorted(frame.station_id[valid].unique())}
    for k in HIGH_TIERS:
        event = target[valid] >= k
        out[RULE_SPEC["categories"][k]] = {
            "event_days": int(frame.cycle[valid][event].dt.date.nunique()),
            "direct": event_counts(event, direct[valid] >= k),
            "review": event_counts(event, review[valid] >= k),
        }
    return out


def boundary_checks(model):
    """Construct near misses just outside each rule and clean controls, without labels."""
    t = model.thresholds
    tests = []
    for name, fm, rh, wind in (
        ("Elevated", t["elevated_fm"], t["elevated_rh"], t["elevated_wind"]),
        ("Elevated", t["elevated_fm"], t["elevated_very_dry_rh"], t["elevated_very_dry_wind"]),
        ("Critical", t["elevated_fm"], t["critical_rh"], t["critical_wind"]),
        ("Extreme", t["extreme_fm"], t["extreme_rh"], t["extreme_wind"]),
    ):
        for mode, df, dh, dw in (("inside", -.5, -2, 1), ("wind_short", -.5, -2, -.5),
                                 ("humidity_high", -.5, 1, 1), ("moisture_high", .2, -2, 1)):
            tests.append((name, mode, fm+df, rh+dh, wind+dw))
    tests.extend([("Low", "wet", 25., 80., 3.), ("Low", "calm_humid", 12., 75., 0.)])
    frame = pd.DataFrame(tests, columns=["boundary", "case", "fuel_moisture", "rh", "wind_kt"])
    frame["wind_speed_ms"] = frame.wind_kt / MPS_TO_KNOTS
    frame["published"], frame["snow"] = np.nan, False
    base = model.categorize(frame.fuel_moisture, frame.rh, frame.wind_kt, model.thresholds)
    _, review, _ = detect(frame, base, base, model)
    frame["raw"] = [RULE_SPEC["categories"][k] for k in base]
    frame["review"] = [RULE_SPEC["categories"][k] if k >= 2 else None for k in review]
    return frame.drop(columns=["wind_speed_ms", "published", "snow"]).to_dict("records")


def audit(root, bundle, start, end, *, legacy=False):
    model = StationMOS(bundle, RULE_SPEC, category_vectorized)
    if end < start:
        raise ValueError("end precedes start")
    if legacy:
        if end >= date(2026, 3, 27):
            raise ValueError("legacy check requires dates before the March 27 wind change")
    elif start <= utc(model.meta["trained_through"]).date():
        raise ValueError("use dates after the fitted model's calibration period")
    frame, _, qc = build_panel(root, start=start.strftime("%Y%m%d"), end=end.strftime("%Y%m%d"))
    report = {"bundle_sha256": sha256(bundle / "bundle.json"), "qc_flags": qc,
              "start": start.isoformat(), "end": end.isoformat(),
              "synthetic_checks_only": boundary_checks(model)}
    if legacy:
        report["status"] = "pre-change wind sensitivity check only, no MOS corrections"
        report["as_archived"] = summarize(frame, model, raw_only=True)
        report["wind_scaled_0.8"] = summarize(frame, model, wind_factor=.8, raw_only=True)
    else:
        report["status"] = "historical replay, forecast receipt times unavailable"
        for key, group in frame.groupby(frame.station_id.isin(model.stations)):
            report["corrected" if key else "baseline_only"] = summarize(group, model)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=paths.DATA_ROOT)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new report path")
    result = audit(args.data_root, args.bundle, args.start, args.end, legacy=args.legacy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, result)
    print(args.output, result["status"])
