"""Everything the API needs to run the fire_escape models from the HRRR forecast, and a test of that path.

    python -m fire_escape.serving extract     # county day-values from every cached HRRR 12z run (slow, cached)
    python -m fire_escape.serving adapter     # fit the HRRR -> gridMET / airport feature map; report its fit
    python -m fire_escape.serving backtest    # score the HRRR-driven county model on NERIS 2026
    python -m fire_escape.serving release     # write the release folder the API reads (bundles, adapter, fuel grid)

The models were fitted on gridMET and airport observations; live they are fed the HRRR forecast. `backtest`
measures what that swap costs on fires the model never saw, instead of assuming it costs nothing.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paths
from fire_escape import build_dataset as bd
from fire_escape import county_days, county_test, hrrr_day, predict
from fire_escape import features as ft

HRRR_FILE = re.compile(r"hrrr_(\d{8})_12z_f04-15\.nc$")
COUNTY_HRRR = paths.FIRE_ESCAPE_DIR / "county_hrrr_days.parquet"
ADAPTER = paths.FIRE_ESCAPE_DIR / "hrrr_adapter.json"
RELEASE_DIR = paths.MODELS_DIR / "fire_escape_release"
ADAPTER_TEST_FROM = "2025-01-01"        # the adapter is fitted on 2014-2020 and checked on 2025-2026
# Regular lat/lon grid the fuel map is summarised on for the API (it samples the nearest point for whatever
# HRRR crop it is handed). 0.03 degrees is about the HRRR spacing.
FUEL_GRID = {"west": -95.9, "east": -89.0, "south": 35.9, "north": 40.7, "step": 0.03}
STALE_FEATURES = ("precip_1d_mm", "precip_3d_mm", "precip_7d_mm", "precip_30d_mm", "days_since_rain",
                  "fm100_prev", "fm1000_prev", "erc_prev")


def hrrr_files() -> dict[str, Path]:
    """Local date (YYYY-MM-DD) -> cached 12z file."""
    out = {}
    for path in sorted(paths.CACHE_HRRR_DIR.glob("hrrr_*_12z_f04-15.nc")):
        match = HRRR_FILE.search(path.name)
        if match:
            day = match.group(1)
            out[f"{day[:4]}-{day[4:6]}-{day[6:]}"] = path
    return out


def cell_counties(lat: np.ndarray, lon: np.ndarray, fips: list[str]) -> np.ndarray:
    """Index into `fips` of the county containing each cell; -1 outside Missouri."""
    assigned = county_days.assign_county(lat.ravel(), lon.ravel())
    position = {code: i for i, code in enumerate(fips)}
    return np.array([position.get(code, -1) if code is not None else -1 for code in assigned]).reshape(lat.shape)


def extract() -> pd.DataFrame:
    """County means of the HRRR day values for every cached run."""
    import geopandas as gpd

    counties = gpd.read_file(county_days.COUNTIES).sort_values("fips")
    fips = counties["fips"].astype(str).tolist()
    centroid_lat = counties.geometry.representative_point().y.to_numpy()
    rows, membership = [], {}
    for day, path in hrrr_files().items():
        try:
            data = hrrr_day.read_cache_file(path)
        except Exception as exc:                                    # a truncated cache file is skipped, and said so
            print(f"skip {path.name}: {exc}", flush=True)
            continue
        if data["t2m"] is None or data["t2m"].shape[0] < 10:
            continue
        shape = data["lat"].shape
        if shape not in membership:
            membership[shape] = cell_counties(data["lat"], data["lon"], fips)
        values = hrrr_day.aggregate(data["t2m"], data["r2"], data["u10"], data["v10"], data["tp"], data["gust"])
        frame = pd.DataFrame({name: hrrr_day.county_mean(grid, membership[shape], len(fips)) for name, grid in values.items()})
        frame["fips"], frame["date"] = fips, pd.Timestamp(day)
        frame["clear_sky_wm2"] = ft.clear_sky_wm2(centroid_lat, np.full(len(fips), pd.Timestamp(day).dayofyear))[0]
        rows.append(frame)
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(COUNTY_HRRR, index=False)
    return out


def targets() -> pd.DataFrame:
    """The gridMET / airport county features of every county-day, training years and 2025-2026."""
    columns = ["fips", "date", *hrrr_day.ADAPTED]
    return pd.concat([pd.read_parquet(paths.FIRE_ESCAPE_COUNTY_DATASET, columns=columns),
                      pd.read_parquet(paths.FIRE_ESCAPE_COUNTY_NERIS, columns=columns)], ignore_index=True)


def fit_adapter() -> dict:
    """Ordinary least squares of each adapted feature on the HRRR day values, fitted before ADAPTER_TEST_FROM
    and checked after it."""
    table = pd.read_parquet(COUNTY_HRRR).merge(targets(), on=["fips", "date"], suffixes=("", "_target"))
    predictors = list(hrrr_day.PREDICTORS)
    table = table.dropna(subset=predictors)
    fit_rows, test_rows = table[table.date < ADAPTER_TEST_FROM], table[table.date >= ADAPTER_TEST_FROM]
    adapter = {"predictors": predictors, "features": {}, "fit_days": int(fit_rows.date.nunique()), "test_days": int(test_rows.date.nunique())}
    for name in hrrr_day.ADAPTED:
        column = f"{name}_target" if f"{name}_target" in table.columns else name
        known = fit_rows[column].notna()
        design = np.c_[np.ones(known.sum()), fit_rows.loc[known, predictors].to_numpy()]
        solution, *_ = np.linalg.lstsq(design, fit_rows.loc[known, column].to_numpy(), rcond=None)
        spec = {"intercept": float(solution[0]), "coefficients": dict(zip(predictors, map(float, solution[1:]))),
                "low": float(fit_rows[column].min()), "high": float(fit_rows[column].max())}
        check = test_rows[test_rows[column].notna()]
        estimate = hrrr_day.adapt({"predictors": predictors, "features": {name: spec}}, {p: check[p].to_numpy() for p in predictors})[name]
        truth = check[column].to_numpy()
        spec["test_r2"] = float(1.0 - np.sum((truth - estimate) ** 2) / np.sum((truth - truth.mean()) ** 2))
        spec["test_mean_abs_error"] = float(np.mean(np.abs(truth - estimate)))
        adapter["features"][name] = spec
    ADAPTER.write_text(json.dumps(adapter, indent=1), encoding="utf-8")
    return adapter


def hrrr_driven_panel(adapter: dict, stale_days: int = 0) -> pd.DataFrame:
    """The 2025-2026 county panel with the weather features replaced by HRRR through the adapter, as the API
    will compute them. `stale_days` > 0 also ages the gridMET-derived features (rain history, fuel moisture)
    by that many days, as when gridMET's latest day is behind."""
    panel = pd.read_parquet(paths.FIRE_ESCAPE_COUNTY_NERIS).sort_values(["fips", "date"]).reset_index(drop=True)
    hrrr = pd.read_parquet(COUNTY_HRRR)
    merged = panel.merge(hrrr, on=["fips", "date"], how="inner", suffixes=("", "_hrrr"))
    adapted = hrrr_day.adapt(adapter, {p: merged[f"{p}_hrrr" if f"{p}_hrrr" in merged.columns else p].to_numpy() for p in adapter["predictors"]})
    for name, values in adapted.items():
        merged[name] = values
    if stale_days:
        aged = panel.groupby("fips")[list(STALE_FEATURES)].shift(stale_days)
        aged["days_since_rain"] = np.minimum(aged["days_since_rain"] + stale_days, ft.RAIN_LOOKBACK_DAYS)
        aged[["fips", "date"]] = panel[["fips", "date"]]
        merged = merged.drop(columns=list(STALE_FEATURES)).merge(aged, on=["fips", "date"], how="left")
    doy, lat = merged["date"].dt.dayofyear.to_numpy(), county_latitudes(merged["fips"])
    physical = ft.pfdi(merged.tmax_c.to_numpy(), merged.rh_min.to_numpy(), merged.wind_ms.to_numpy(), merged.srad_wm2.to_numpy(), lat, doy)
    merged["pfdi_flame_ft"], merged["pfdi_fm1"] = physical["pfdi_flame_ft"], physical["pfdi_fm1"]
    merged["pfdi_peak_flame_ft"] = ft.pfdi(merged.tmax_c.to_numpy(), merged.rh_min.to_numpy(), merged.stn_wind_peak_ms.to_numpy(),
                                           merged.srad_wm2.to_numpy(), lat, doy, gust_ms=merged.stn_gust_peak_ms.to_numpy())["pfdi_flame_ft"]
    return merged


def county_latitudes(fips: pd.Series) -> np.ndarray:
    import geopandas as gpd

    counties = gpd.read_file(county_days.COUNTIES)
    lat = dict(zip(counties["fips"].astype(str), counties.geometry.representative_point().y))
    return fips.astype(str).map(lat).to_numpy()


def backtest() -> dict:
    adapter = json.loads(ADAPTER.read_text(encoding="utf-8"))
    bundle = predict.load_bundle(paths.FIRE_ESCAPE_COUNTY_CANDIDATE_DIR)
    hrrr_days = set(pd.read_parquet(COUNTY_HRRR, columns=["date"]).date.unique())
    reference = pd.read_parquet(paths.FIRE_ESCAPE_COUNTY_NERIS)
    reference = reference[reference.date.isin(hrrr_days)]            # the same county-days in every row of the table
    report = {"gridmet_and_airports": county_test.evaluate(reference, bundle),
              "hrrr_forecast": county_test.evaluate(hrrr_driven_panel(adapter), bundle),
              "hrrr_forecast_gridmet_2_days_behind": county_test.evaluate(hrrr_driven_panel(adapter, stale_days=1), bundle)}
    (paths.REPORTS_DIR / "fire_escape_serving_backtest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def fuel_grid() -> dict[str, np.ndarray]:
    """Fuel shares and canopy cover within 1 km of each point of FUEL_GRID."""
    lat = np.arange(FUEL_GRID["south"], FUEL_GRID["north"] + 1e-9, FUEL_GRID["step"])
    lon = np.arange(FUEL_GRID["west"], FUEL_GRID["east"] + 1e-9, FUEL_GRID["step"])
    grid_lon, grid_lat = np.meshgrid(lon, lat)
    codes, canopy = bd.fuel_windows(grid_lat.ravel(), grid_lon.ravel(), paths.STATIC_SOURCE_DIR)
    out = {name: values.reshape(grid_lat.shape).astype("float32") for name, values in ft.fuel_fractions(codes).items()}
    return {"lat": lat, "lon": lon, **out, "canopy_cover_pct": canopy.reshape(grid_lat.shape).astype("float32")}


def release() -> Path:
    """bundles + adapter + fuel grid in one folder; point the API's SMF_FIRE_ESCAPE_BUNDLE at a copy of it."""
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    for name, source in (("county", paths.FIRE_ESCAPE_COUNTY_CANDIDATE_DIR), ("fire", paths.FIRE_ESCAPE_CANDIDATE_DIR)):
        shutil.copytree(source, RELEASE_DIR / name, dirs_exist_ok=True)
    shutil.copyfile(ADAPTER, RELEASE_DIR / "hrrr_adapter.json")
    np.savez_compressed(RELEASE_DIR / "fuel_grid.npz", **fuel_grid())
    backtest_report = paths.REPORTS_DIR / "fire_escape_serving_backtest.json"
    if backtest_report.is_file():
        shutil.copyfile(backtest_report, RELEASE_DIR / "serving_backtest.json")
    return RELEASE_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("extract", "adapter", "backtest", "release"))
    args = parser.parse_args()
    if args.step == "extract":
        table = extract()
        print(COUNTY_HRRR, table.shape, table.date.min().date(), table.date.max().date())
    elif args.step == "adapter":
        adapter = fit_adapter()
        print(f"fitted on {adapter['fit_days']} days, checked on {adapter['test_days']} days")
        for name, spec in adapter["features"].items():
            print(f"  {name:18} R2 {spec['test_r2']:.3f}  mean abs error {spec['test_mean_abs_error']:.2f}")
    elif args.step == "backtest":
        for label, body in backtest().items():
            print(label, body["county_days"], "county-days")
            for outcome, rows in body["outcomes"].items():
                row = rows["model:escape_10ac"]
                print(f"  {outcome:19} events={row['events']:5}  AUC {row['auc']} {row.get('auc_90')}")
    else:
        print(release())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
