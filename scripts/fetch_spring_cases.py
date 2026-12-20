"""Retrieve full 12Z forecast windows for selected spring event days.

The station samples are targeted severe-weather cases for diagnostic work.
They carry a separate source and selection label from the continuous archive.
"""
from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import eccodes as ec
import numpy as np
import pandas as pd
import requests

FIELDS = {
    "TMP": ("2 m above ground", "K"),
    "RH": ("2 m above ground", "%"),
    "UGRD": ("10 m above ground", "m s**-1"),
    "VGRD": ("10 m above ground", "m s**-1"),
}
BUCKET = "https://storage.googleapis.com/high-resolution-rapid-refresh"


def combine_pairs(root, targeted):
    """Write one modeling table with an explicit sampling indicator."""
    cached = pd.read_parquet(root / "hrrr-station-pairs.parquet")
    cached["selection"] = "available-cache"
    targeted = targeted.copy()
    targeted["source_forecast"] = targeted.source_url
    targeted["grid_distance_km"] = targeted[[f"{field}_grid_km" for field in FIELDS]].max(axis=1)
    targeted["category"] = targeted.category.fillna(-1).astype(int)
    combined = pd.concat([cached, targeted[cached.columns]], ignore_index=True)
    if combined.duplicated(["stid", "cycle_utc", "lead_hours"]).any():
        raise RuntimeError("duplicate station-cycle-lead in combined table")
    combined = combined.sort_values(["cycle_utc", "lead_hours", "stid"]).reset_index(drop=True)
    combined.to_parquet(root / "historical-station-pairs.parquet", index=False)
    counts = pd.crosstab([combined.cycle_utc.dt.year, combined.selection], combined.category)
    counts = counts.reindex(columns=range(-1, 5), fill_value=0)
    counts.columns = ["Unavailable", "Low", "Moderate", "Elevated", "Critical", "Extreme"]
    counts.to_csv(root / "historical-match-counts.csv", index_label=["year", "selection"])


def fetch_hour(root, day, lead, sites, reference_grid=None):
    destination = root / f"{day:%Y%m%d}_{lead:02d}.parquet"
    if destination.exists():
        return
    file = f"hrrr.t12z.wrfsfcf{lead:02d}.grib2"
    url = f"{BUCKET}/hrrr.{day:%Y%m%d}/conus/{file}"
    response = requests.get(url + ".idx", timeout=40)
    response.raise_for_status()
    entries = [s.split(":") for s in response.text.splitlines()]
    result = sites.copy()
    for field, (height, units) in FIELDS.items():
        indices = [i for i, entry in enumerate(entries) if entry[3:5] == [field, height]]
        if len(indices) != 1:
            raise RuntimeError(f"{file}: ambiguous or missing {field}")
        i = indices[0]
        start, end = int(entries[i][1]), int(entries[i + 1][1]) - 1
        if not 0 < end - start < 6_000_000:
            raise RuntimeError("unexpected GRIB byte range")
        with requests.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=60) as r:
            if r.status_code != 206:
                raise RuntimeError(f"expected HTTP 206 for {field}, received {r.status_code}")
            content = r.content
        if len(content) != end - start + 1:
            raise RuntimeError("incomplete GRIB message")
        gid = ec.codes_new_from_message(content)
        try:
            valid = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=12 + lead)
            if (ec.codes_get(gid, "validityDate") != int(valid.strftime("%Y%m%d"))
                    or ec.codes_get(gid, "validityTime") != valid.hour * 100
                    or ec.codes_get(gid, "units") != units):
                raise RuntimeError("GRIB time or units mismatch")
            grid_hash = ec.codes_get(gid, "md5GridSection")
            if reference_grid != grid_hash:
                nearest = ec.codes_grib_find_nearest_multiple(gid, False, sites.latitude.tolist(), sites.longitude.tolist())
                sites = sites.assign(grid_index=[n.index for n in nearest], grid_distance_km=[n.distance for n in nearest])
                reference_grid = grid_hash
            values = ec.codes_get_double_elements(gid, "values", sites.grid_index.tolist())
            result[field] = np.where(sites.grid_distance_km < 5, values, np.nan)
            result[f"{field}_grid_km"] = sites.grid_distance_km
            result[f"{field}_sha256"] = hashlib.sha256(content).hexdigest()
            result[f"{field}_byte_range"] = f"{start}-{end}"
        finally:
            ec.codes_release(gid)
    result["source_url"] = url
    result["cycle_utc"] = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=12)
    result["valid_utc"] = result.cycle_utc + pd.Timedelta(hours=lead)
    result["lead_hours"] = lead
    result["hrrr_temp_c"] = result.TMP - 273.15
    result["hrrr_rh_pct"] = result.RH
    result["hrrr_10m_wind_ms"] = np.hypot(result.UGRD, result.VGRD)
    result["hrrr_estimated_fire_wind_ms"] = result.hrrr_10m_wind_ms * .8
    temporary = destination.with_suffix(".tmp")
    result.drop(columns=list(FIELDS)).to_parquet(temporary, index=False)
    temporary.replace(destination)
    print(f"{day} f{lead:02d}: {len(result)} stations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--dates", required=True, nargs="+", type=date.fromisoformat)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--grid-reference", type=Path, help="Local HRRR GRIB field for reusable station grid indices")
    args = parser.parse_args()
    folder = args.root / "targeted-hrrr"
    folder.mkdir(parents=True, exist_ok=True)
    obs = pd.read_parquet(args.root / "observations.parquet")
    reference_grid = None
    if args.grid_reference:
        with args.grid_reference.open("rb") as source:
            gid = ec.codes_grib_new_from_file(source)
            try:
                reference_grid = ec.codes_get(gid, "md5GridSection")
                all_sites = obs[obs.observed_at.dt.date.isin(args.dates)][["latitude", "longitude"]].drop_duplicates()
                nearest = ec.codes_grib_find_nearest_multiple(gid, False, all_sites.latitude.tolist(),
                                                              all_sites.longitude.tolist())
                all_sites = all_sites.assign(grid_index=[n.index for n in nearest],
                                             grid_distance_km=[n.distance for n in nearest])
            finally:
                ec.codes_release(gid)
        print(f"Reusable grid positions verified for {len(all_sites)} station locations", flush=True)
    # Isolate the native GRIB decoder in a process per worker.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = []
        for day in args.dates:
            sites = obs[obs.observed_at.dt.date == day][["stid", "latitude", "longitude"]].drop_duplicates("stid")
            if sites.empty:
                raise RuntimeError(f"No station observations for {day}")
            if reference_grid:
                sites = sites.merge(all_sites, on=["latitude", "longitude"], validate="many_to_one")
            tasks.extend(pool.submit(fetch_hour, folder, day, lead, sites, reference_grid) for lead in range(4, 16))
        for future in as_completed(tasks):
            future.result()
    forecast = pd.concat([pd.read_parquet(path) for path in sorted(folder.glob("*.parquet"))], ignore_index=True)
    forecast = forecast.sort_values("valid_utc")
    obs = obs.sort_values("observed_at")
    paired = pd.merge_asof(forecast, obs.drop(columns=["latitude", "longitude"]),
                           left_on="valid_utc", right_on="observed_at", by="stid",
                           direction="nearest", tolerance=pd.Timedelta(minutes=30))
    # Initial fuel moisture comes from an observation at or before model cycle.
    initial = obs[obs.obs_fm.notna()][["stid", "observed_at", "obs_fm"]].rename(
        columns={"observed_at": "initial_observed_at", "obs_fm": "initial_fm10_pct"})
    paired = pd.merge_asof(paired.sort_values("cycle_utc"), initial, by="stid", left_on="cycle_utc",
                           right_on="initial_observed_at", direction="backward", tolerance=pd.Timedelta(hours=3))
    paired["selection"] = "severe-event-day"
    paired.to_parquet(args.root / "targeted-hrrr-pairs.parquet", index=False)
    if (args.root / "hrrr-station-pairs.parquet").exists():
        combine_pairs(args.root, paired)
    print(pd.crosstab(paired.cycle_utc.dt.date, paired.category).to_string(), flush=True)


if __name__ == "__main__":
    main()
