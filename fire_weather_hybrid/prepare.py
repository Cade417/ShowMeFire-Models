"""Explicitly diagnostic migration of the existing station archives.

These archives do not record source receipt times or 1000-h fuel states. The
output preserves those limitations; it is not prospective verification evidence.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .contracts import FEATURES, feature_matrix
from .moisture import equilibrium
from .runtime import dewpoint
from .train import write_json
from .trees import sha256


def prepare(data_root, output):
    data_root, output = Path(data_root), Path(output)
    aligned_path = data_root/"aligned"/"station_leads_v4_precipitation-v1.csv"
    physical_path = data_root/"fire_weather_ml"/"station_panel.csv"
    aligned, physical = pd.read_csv(aligned_path), pd.read_csv(physical_path)
    for frame in (aligned, physical):
        frame["valid_time"] = pd.to_datetime(frame.valid_time, utc=True)
    aligned["issued_at"] = pd.to_datetime(aligned.forecast_init_time, utc=True)+pd.Timedelta(hours=1)
    aligned = aligned[aligned.valid_time >= aligned.issued_at].copy()
    # Do not use RTMA realized weather as an issuance-time predictor.
    static_names = ["fuel_model_code", "slope_deg", "aspect_deg", "canopy_cover_pct", "canopy_height_m"]
    targets = ["ros_ch_per_h", "fireline_intensity_kw_per_m"]
    reference = physical[["station_id", "valid_time", *static_names, *targets]].drop_duplicates(["station_id", "valid_time"])
    panel = aligned.merge(reference, on=["station_id", "valid_time"], how="inner", validate="many_to_one")
    if panel.empty:
        raise ValueError("archives have no coincident station/valid-time pairs")
    rows = []
    for (issued, valid), group in panel.groupby(["issued_at", "valid_time"], sort=True):
        lead = (valid-issued).total_seconds()/3600
        t, h = group.hrrr_temp_c.to_numpy(), group.hrrr_rh.to_numpy()
        fields = {"temp_c": t, "rh_pct": h, "dewpoint_c": dewpoint(t, h), "wind_speed_ms": group.hrrr_wind_ms.to_numpy(),
                  "precip_mm": group.hrrr_precip_increment_mm.to_numpy(),
                  "fm10_pct": group.initial_fm.to_numpy()+(equilibrium(t,h)-group.initial_fm.to_numpy())*(-np.expm1(-(lead+1)/10)),
                  "observation_age_hours": group.initial_age_hours.to_numpy(),
                  **{name: group[name].to_numpy() for name in static_names if name != "aspect_deg"},
                  "aspect_sin": np.sin(np.radians(group.aspect_deg.to_numpy())),
                  "aspect_cos": np.cos(np.radians(group.aspect_deg.to_numpy())), "burnable_fraction": np.ones(len(group))}
        features = pd.DataFrame(feature_matrix(fields, valid.to_pydatetime(), issued.to_pydatetime(), (len(group),)), columns=FEATURES)
        features["issued_at"], features["valid_time"], features["available_at"] = issued, valid, issued
        features["station_id"] = group.station_id.to_numpy()
        features["lat"], features["lon"] = group.lat.to_numpy(), group.lon.to_numpy()
        features["target_ros_m_min"] = group.ros_ch_per_h.to_numpy()*20.1168/60
        features["target_intensity_kw_m"] = group.fireline_intensity_kw_per_m.to_numpy()
        for task, label, mask, baseline in (("rh_pct_residual", "target_rh", "target_rh_mask", h),
                                          ("wind_speed_ms_residual", "target_wind_ms", "target_wind_mask", fields["wind_speed_ms"]),
                                          ("fm10_pct_residual", "target_fm", "target_mask", fields["fm10_pct"])):
            features[f"target_{task}"] = np.where(group[mask].to_numpy() > 0, group[label].to_numpy()-baseline, np.nan)
        features["legacy_availability_assumed"] = True
        features["behavior_truth_kind"] = "legacy_physical_reference"
        rows.append(features)
    result = pd.concat(rows, ignore_index=True)
    from .observations import attach
    result=attach(result,data_root/"archive/raw_data")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output, index=False)
    write_json(output.with_suffix(".manifest.json"), {"rows": len(result), "sources": {str(p):sha256(p) for p in (aligned_path, physical_path)},
        "status": "diagnostic_only", "limitations": ["receipt times assumed, not recorded", "physical labels inherit legacy moisture conditioning",
        "no independently measured gridded behavior", "fm1/fm100/fm1000 unavailable in migrated forecast features",
        "historical sensor receipt times unrecorded", "RAWS wind height uses the documented network standard, not audited site metadata",
        "non-RAWS wind labels require explicit sensor heights and are excluded", "station-only risk reference"],
        "observation_units":{"temperature":"Recorded degF/degC only; missing unit labels excluded","wind":"Recorded knots/mph/m/s -> m/s; RAWS 20ft -> 10m neutral open-wind","fuel":"Percent; Synoptic gm verified identical to percent; missing units excluded"},
        "classifier_target":"observed numerical criteria; seasonal readiness/collaborative exceptions remain separate"})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"prepared {len(prepare(args.data_root, args.output))} diagnostic rows")

