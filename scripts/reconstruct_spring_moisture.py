"""Reconstruct causal 10-hour fuel moisture from archived HRRR station weather."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import paths
from fire_weather_hybrid.moisture import equilibrium
from spatial.precipitation import decode_forecast_precipitation


def cached_rain(root, pairs):
    import xarray as xr
    from scipy.spatial import cKDTree

    output = []
    for i, (file, rows) in enumerate(pairs.groupby("source_forecast"), 1):
        if rows.selection.iloc[0] != "available-cache":
            continue
        sites = rows[["stid", "latitude", "longitude"]].drop_duplicates("stid")
        with xr.open_dataset(paths.CACHE_HRRR_DIR / file, decode_timedelta=True) as ds:
            latitude, longitude = ds.latitude.values, (ds.longitude.values + 180) % 360 - 180
            scale = math.cos(math.radians(38))
            tree = cKDTree(np.column_stack((latitude.ravel(), longitude.ravel() * scale)))
            distance, indices = tree.query(np.column_stack((sites.latitude, sites.longitude * scale)))
            y, x = np.unravel_index(indices, latitude.shape)
            rain = ds[["tp"]].isel(y=xr.DataArray(y, dims="site"), x=xr.DataArray(x, dims="site")).load()
            decoded = decode_forecast_precipitation(rain)
            cumulative = decoded.cumulative_mm.values.copy()
            cumulative[:, distance * 111.2 > 5] = np.nan
            times = pd.to_datetime(ds.valid_time.values, utc=True)
            output.append(pd.DataFrame({
                "stid": np.tile(sites.stid, len(times)),
                "valid_utc": times.repeat(len(sites)),
                "cycle_utc": rows.cycle_utc.iloc[0],
                "forecast_rain_mm": cumulative.ravel(),
            }))
        if i % 100 == 0:
            print(f"Extracted precipitation for {i} cached cycles", flush=True)
    out = pd.concat(output, ignore_index=True)
    out.to_parquet(root / "cached-forecast-rain.parquet", index=False)
    return out


def reconstruct(pairs, observations, rain):
    """Use the 10 h relaxation estimate and forecast cumulative wetting only.

    The first available HRRR hour approximates the weather between initialization
    and lead four, with interpolation from a recent pre-cycle weather observation.
    Missing precipitation is marked; no observed valid-hour rain enters the state.
    """
    age = (pairs.cycle_utc - pairs.initial_observed_at).dt.total_seconds() / 3600
    if (pairs.initial_fm10_pct.notna() & ~age.between(0, 3)).any():
        raise ValueError("initial fuel moisture must be observed within the three hours before the cycle")
    pairs = pairs.merge(rain, on=["stid", "cycle_utc", "valid_utc"], how="left", validate="one_to_one")
    initial = observations.dropna(subset=["obs_temp", "obs_rh"])[["stid", "observed_at", "obs_temp", "obs_rh"]].rename(
        columns={"observed_at": "initial_weather_at", "obs_temp": "initial_temp_c", "obs_rh": "initial_rh_pct"})
    pairs = pd.merge_asof(pairs.sort_values("cycle_utc"), initial.sort_values("initial_weather_at"),
                          by="stid", left_on="cycle_utc", right_on="initial_weather_at",
                          direction="backward", tolerance=pd.Timedelta(hours=3))
    pairs = pairs.sort_values(["cycle_utc", "stid", "lead_hours"]).reset_index(drop=True)
    groups = pairs.groupby(["cycle_utc", "stid"], sort=False).ngroup().to_numpy()
    n = groups.max() + 1
    prior = np.full(n, np.nan)
    past_eq = np.full(n, np.nan)
    prior_rain = np.zeros(n)
    elapsed = np.zeros(n)
    reconstructed = np.full(len(pairs), np.nan)
    missing_rain = np.zeros(len(pairs), bool)
    initialized = np.zeros(len(pairs), bool)
    eq = equilibrium(pairs.hrrr_temp_c, pairs.hrrr_rh_pct)
    initial_eq = equilibrium(pairs.initial_temp_c, pairs.initial_rh_pct)
    for lead in sorted(pairs.lead_hours.unique()):
        rows = np.flatnonzero(pairs.lead_hours.to_numpy() == lead)
        g = groups[rows]
        first = elapsed[g] == 0
        anchor = pairs.initial_fm10_pct.to_numpy()[rows]
        age = (pairs.cycle_utc - pairs.initial_observed_at).dt.total_seconds().to_numpy()[rows] / 3600
        valid_anchor = np.isfinite(anchor) & (age >= 0) & (age <= 3)
        initial_e = np.where(np.isfinite(initial_eq[rows]), initial_eq[rows], eq[rows])
        initial_m = np.where(valid_anchor, anchor, initial_e)
        # Evolve a stale initial observation to cycle time from pre-cycle weather.
        initial_m = initial_e + (initial_m - initial_e) * np.exp(-np.where(valid_anchor, age, 0) / 10)
        previous = np.where(first, initial_m, prior[g])
        target = np.where(first, (initial_e + eq[rows]) / 2, (past_eq[g] + eq[rows]) / 2)
        duration = lead - elapsed[g]
        dry = target + (previous - target) * np.exp(-duration / 10)
        cumulative = pairs.forecast_rain_mm.to_numpy()[rows]
        valid_rain = np.isfinite(cumulative) & np.isfinite(prior_rain[g]) & (cumulative >= prior_rain[g] - 1e-6)
        increment = np.where(valid_rain, np.maximum(cumulative - prior_rain[g], 0), 0)
        wet = dry + (60 - dry) * (-np.expm1(-increment / (2.5 * np.sqrt(10))))
        reconstructed[rows] = np.clip(wet, 0, 60)
        missing_rain[rows] = ~valid_rain
        initialized[rows] = valid_anchor
        prior[g], past_eq[g], prior_rain[g], elapsed[g] = reconstructed[rows], eq[rows], cumulative, lead
    pairs["lag_fm10_pct"] = reconstructed
    pairs["rain_unknown"] = missing_rain
    pairs["observed_initial_available"] = initialized
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    root = args.root
    pairs = pd.read_parquet(root / "historical-station-pairs.parquet")
    observations = pd.read_parquet(root / "observations.parquet")
    cached = root / "cached-forecast-rain.parquet"
    rain = pd.read_parquet(cached) if cached.exists() else cached_rain(root, pairs)
    targeted = root / "targeted-forecast-rain.parquet"
    if targeted.exists():
        rain = pd.concat([rain, pd.read_parquet(targeted)], ignore_index=True)
    reconstructed = reconstruct(pairs, observations, rain)
    reconstructed.to_parquet(root / "reconstructed-fuel-moisture.parquet", index=False)
    summary = {"rows": len(reconstructed), "forecast_moisture": int(reconstructed.lag_fm10_pct.notna().sum()),
               "initial_observation": int(reconstructed.observed_initial_available.sum()),
               "unknown_rain_interval": int(reconstructed.rain_unknown.sum())}
    (root / "reconstruction-summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
