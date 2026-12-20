"""Collect unit-verified Missouri RAWS spring observations, then pair cached HRRR runs.

Monthly source responses are immutable and reusable. Network access is only
needed for the download stage. Run with --stage build for offline processing.
"""
from __future__ import annotations

import argparse
import calendar
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths
from core.observation_qc import apply_qc
from fire_weather_hybrid.station_mos import MPS_TO_KNOTS
from risk_fusion.rule_uncertainty import category_vectorized
from spatial.rule_contract import CATEGORY_LABELS, RULE_SPEC

API = "https://api.synopticdata.com/v2/stations"
VARIABLES = "fuel_moisture,relative_humidity,air_temp,wind_speed,wind_gust,solar_radiation,precip_accum"
UNITS = "english,fuel_moisture|%"


def validate_units(body):
    units = body.get("UNITS", {})
    if (units.get("air_temp"), units.get("wind_speed"), units.get("relative_humidity"),
        units.get("fuel_moisture")) != ("Fahrenheit", "knots", "%", "%"):
        raise RuntimeError(f"Required measurement units missing or unexpected: {units}")
    return units


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    temp.replace(path)


def query(session, endpoint, token, params):
    try:
        response = session.get(f"{API}/{endpoint}", params={"token": token, **params}, timeout=90)
        if response.status_code != 200:
            raise RuntimeError(f"Synoptic HTTP {response.status_code}; retry-after={response.headers.get('Retry-After')}")
        data = response.json()
    except requests.RequestException as error:
        raise RuntimeError(f"Synoptic request failed: {type(error).__name__}") from None
    if data.get("SUMMARY", {}).get("RESPONSE_CODE") != 1:
        message = str(data.get("SUMMARY", {}).get("RESPONSE_MESSAGE", "unknown response"))
        raise RuntimeError(message.replace(token, "[redacted]")[:250])
    return data


def download(root, years, request_limit=None):
    load_dotenv(paths.REPO_ROOT / ".env")
    token = os.getenv("SYNOPTIC_API_TOKEN")
    if not token:
        raise RuntimeError("Synoptic token is not configured")
    folder = root / "source"
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "download-manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"months": {}}
    with requests.Session() as session:
        metadata = query(session, "metadata", token, {"state": "MO", "network": "2"})
        station_count = len(metadata["STATION"])
        if station_count == 0 or station_count * 31 * 24 > 100_000:
            raise RuntimeError("Monthly requests exceed the verified station-hour ceiling")
        manifest["station_inventory"] = station_count
        manifest["monthly_upper_bound_station_hours"] = station_count * 31 * 24
        manifest["source"] = API + "/timeseries"
        write_json(manifest_path, manifest)
        print(f"Inventory: {station_count} stations; <= {station_count * 31 * 24} station-hours per request", flush=True)
        requests_made = 0
        for year in years:
            for month in (2, 3, 4):
                key = f"{year}-{month:02d}"
                target = folder / f"{key}.json"
                if target.exists():
                    if manifest["months"].get(key, {}).get("status") != "complete":
                        saved = json.loads(target.read_text())
                        validate_units(saved)
                        manifest["months"][key] = {"status": "complete", "stations": len(saved["STATION"]),
                                                   "records": sum(len(s.get("OBSERVATIONS", {}).get("date_time", []))
                                                                  for s in saved["STATION"])}
                        write_json(manifest_path, manifest)
                    continue
                if request_limit is not None and requests_made >= request_limit:
                    return
                days = calendar.monthrange(year, month)[1]
                try:
                    body = query(session, "timeseries", token, {
                        "state": "MO", "network": "2", "start": f"{year}{month:02d}010000",
                        "end": f"{year}{month:02d}{days:02d}2359", "units": UNITS,
                        "obtimezone": "UTC", "vars": VARIABLES, "qc": "on", "qc_remove_data": "on",
                    })
                    units = validate_units(body)
                    write_json(target, {"UNITS": units, "STATION": body["STATION"]})
                    counts = sum(len(s.get("OBSERVATIONS", {}).get("date_time", [])) for s in body["STATION"])
                    manifest["months"][key] = {"status": "complete", "stations": len(body["STATION"]), "records": counts}
                    print(f"{key}: {len(body['STATION'])} stations, {counts:,} records", flush=True)
                    requests_made += 1
                except RuntimeError as error:
                    manifest["months"][key] = {"status": "failed", "reason": str(error)}
                    write_json(manifest_path, manifest)
                    raise
                write_json(manifest_path, manifest)


def build_observations(root):
    records = []
    for file in sorted((root / "source").glob("????-??.json")):
        body = json.loads(file.read_text())
        validate_units(body)
        for station in body["STATION"]:
            if station["STID"] == "MBGM7" or station.get("STATE") != "MO" or str(station.get("MNET_ID")) != "2":
                continue
            obs = station.get("OBSERVATIONS", {})
            for i, stamp in enumerate(obs.get("date_time", [])):
                def value(name):
                    items = obs.get(name + "_set_1", [])
                    v = items[i] if i < len(items) else None
                    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan
                records.append({
                    "stid": station["STID"], "latitude": float(station["LATITUDE"]),
                    "longitude": float(station["LONGITUDE"]), "observed_at": stamp,
                    "obs_temp": (value("air_temp") - 32) * 5 / 9,
                    "obs_rh": value("relative_humidity"), "obs_wind": value("wind_speed") / MPS_TO_KNOTS,
                    "obs_fm": value("fuel_moisture"), "obs_gust_kt": value("wind_gust"),
                    "obs_solar_wm2": value("solar_radiation"), "obs_precip_accum_in": value("precip_accum"),
                    "source_month": file.stem,
                })
    if not records:
        raise RuntimeError("No downloaded observations")
    frame = pd.DataFrame(records)
    frame["observed_at"] = pd.to_datetime(frame.observed_at, utc=True)
    frame = frame.drop_duplicates(["stid", "observed_at"]).sort_values(["observed_at", "stid"])
    cleaned = []
    qc_flags = 0
    for _, group in frame.groupby(frame.observed_at.dt.date):
        good, flags = apply_qc(group)
        cleaned.append(good)
        qc_flags += len(flags)
    frame = pd.concat(cleaned, ignore_index=True)
    frame["category"] = category_vectorized(frame.obs_fm, frame.obs_rh, frame.obs_wind * MPS_TO_KNOTS,
                                            RULE_SPEC["thresholds"])
    frame.to_parquet(root / "observations.parquet", index=False)
    coverage = pd.crosstab(frame.observed_at.dt.year, frame.category).reindex(columns=range(-1, 5), fill_value=0)
    coverage.columns = ["Unavailable", *CATEGORY_LABELS]
    coverage.to_csv(root / "observation-counts.csv", index_label="year")
    frame[frame.category >= 3].to_csv(root / "critical-extreme.csv", index=False)
    print(f"{len(frame):,} observations, {qc_flags:,} local QC flags, {frame.stid.nunique()} stations", flush=True)
    print(coverage.to_string(), flush=True)
    return frame


def pair_hrrr(root, observations):
    """Pair archived forecasts at the nearest grid point, with causal initial moisture."""
    import xarray as xr
    from scipy.spatial import cKDTree

    groups = {day: g for day, g in observations.groupby(observations.observed_at.dt.date)}
    matches = []
    dates = []
    for path in sorted(paths.CACHE_HRRR_DIR.glob("hrrr_20*_12z_f04-15.nc")):
        if path.stat().st_size < 5000:
            continue
        day = datetime.strptime(path.name[5:13], "%Y%m%d").date()
        if day not in groups:
            continue
        cycle = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=12)
        window = pd.concat([groups[day], groups.get((cycle + pd.Timedelta(days=1)).date(), groups[day].iloc[:0])])
        window = window[(window.observed_at >= cycle - pd.Timedelta(hours=3)) &
                        (window.observed_at <= cycle + pd.Timedelta(hours=15, minutes=30))]
        if window.empty:
            continue
        sites = window.drop_duplicates("stid")
        try:
            with xr.open_dataset(path, decode_timedelta=True) as ds:
                lat, lon = ds.latitude.values, ds.longitude.values
                lon = (lon + 180) % 360 - 180
                # Longitude distance is scaled at the Missouri domain latitude.
                factor = math.cos(math.radians(38.))
                grid = cKDTree(np.column_stack((lat.ravel(), lon.ravel() * factor)))
                distance, inds = grid.query(np.column_stack((sites.latitude, sites.longitude * factor)))
                y, x = np.unravel_index(inds, lat.shape)
                sub = ds[["t2m", "r2", "u10", "v10"]].isel(
                    y=xr.DataArray(y, dims="site"), x=xr.DataArray(x, dims="site")).load()
                if (ds.t2m.attrs.get("units"), ds.r2.attrs.get("units"),
                    ds.u10.attrs.get("units"), ds.v10.attrs.get("units")) != ("K", "%", "m s**-1", "m s**-1"):
                    raise ValueError("unexpected HRRR weather units")
                valid_times = pd.to_datetime(ds.valid_time.values, utc=True)
                if pd.Timestamp(ds.time.values, tz="UTC") != cycle:
                    raise ValueError("HRRR cycle mismatch")
                for j, site in enumerate(sites.itertuples()):
                    if distance[j] * 111.2 > 5:
                        continue
                    station = window[window.stid == site.stid].sort_values("observed_at")
                    initial = station[(station.observed_at <= cycle) & station.obs_fm.notna()]
                    initial = initial.iloc[-1] if not initial.empty else None
                    for i, valid in enumerate(valid_times):
                        delta = (station.observed_at - valid).abs()
                        if delta.min() > pd.Timedelta(minutes=30):
                            continue
                        row = station.loc[delta.idxmin()].to_dict()
                        ws = math.hypot(float(sub.u10[i, j]), float(sub.v10[i, j]))
                        row.update(cycle_utc=cycle, valid_utc=valid, lead_hours=(valid-cycle).total_seconds()/3600,
                                   grid_distance_km=distance[j]*111.2, source_forecast=path.name,
                                   hrrr_temp_c=float(sub.t2m[i, j])-273.15, hrrr_rh_pct=float(sub.r2[i, j]),
                                   hrrr_10m_wind_ms=ws, hrrr_estimated_fire_wind_ms=.8*ws,
                                   initial_fm10_pct=initial.obs_fm if initial is not None else np.nan,
                                   initial_observed_at=initial.observed_at if initial is not None else pd.NaT)
                        matches.append(row)
                dates.append(str(day))
        except (OSError, ValueError, KeyError) as error:
            print(f"Skipped {path.name}: {type(error).__name__} {error}", flush=True)
        if len(dates) and len(dates) % 100 == 0:
            print(f"Paired {len(dates)} forecast cycles", flush=True)
    if not matches:
        raise RuntimeError("No matching cached HRRR forecasts")
    frame = pd.DataFrame(matches)
    frame.to_parquet(root / "hrrr-station-pairs.parquet", index=False)
    count = pd.crosstab(frame.cycle_utc.dt.year, frame.category).reindex(columns=range(-1, 5), fill_value=0)
    count.columns = ["Unavailable", *CATEGORY_LABELS]
    count.to_csv(root / "hrrr-match-counts.csv", index_label="year")
    write_json(root / "pair-summary.json", {"processed_cycles": len(dates), "cycles": frame.cycle_utc.nunique(), "rows": len(frame),
                                            "initial_moisture_available": int(frame.initial_fm10_pct.notna().sum()),
                                            "complete_danger_labels": int((frame.category >= 0).sum())})
    print(count.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--stage", choices=["download", "build", "all"], default="all")
    parser.add_argument("--request-limit", type=int)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.stage in ("download", "all"):
        download(args.root, range(args.start_year, args.end_year + 1), args.request_limit)
    if args.stage in ("build", "all"):
        pair_hrrr(args.root, build_observations(args.root))
