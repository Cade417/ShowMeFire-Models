"""Every Missouri county on every day: the same feature vector, and the largest wildfire reported there that day.

    python -m fire_escape.county_days                       # 1992-2020 -> paths.FIRE_ESCAPE_COUNTY_DATASET
    python -m fire_escape.county_days --neris               # 2025-2026 with fire-department outcomes, test only

The fire-by-fire dataset (build_dataset.py) asks "given a fire, does it get away?" and can only use days that
had a fire. This panel asks the question a duty officer asks in the morning: "will a fire get away in this
county today?" - the chance a fire starts AND grows. Days with no fire are the evidence that makes weather
count: `acres` is 0 on them, so `acres >= 10` is "a fire of 10 acres or more was reported here today".

Features are the fire model's (features.py), taken over the county: gridMET averaged over the county's cells,
airport winds at its centroid, fuel shares averaged over the 1 km windows around its cells.

Train it with `python -m fire_escape.train --weather-only --dataset ... ` (paths.FIRE_ESCAPE_COUNTY_*). A county's
fuel shares never change, so here they act as a county label, and what they learn is which counties' fires
reach FPA-FOD (national-forest counties report far more completely). With them the model scored 0.87 on the
fire-department test and without them 0.91, while ranking days WITHIN a county equally well either way.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paths
from fire_escape import build_dataset as bd
from fire_escape import download, neris, stations
from fire_escape import features as ft

COUNTIES = paths.REPO_ROOT / "risk_fusion" / "county_boundaries.geojson"
GRIDMET_VARS = ("tmmx", "rmin", "rmax", "vs", "vpd", "srad", "pr", "fm100", "fm1000", "erc", "bi")


def county_cells(grid: bd.GridMet):
    """(counties frame with fips, lat, lon of the centroid; membership matrix (counties, cells) with rows summing to 1)."""
    import geopandas as gpd

    counties = gpd.read_file(COUNTIES).sort_values("fips").reset_index(drop=True)
    lon, lat = np.meshgrid(grid.lon, grid.lat)
    points = gpd.GeoDataFrame({"cell": np.arange(lat.size)}, geometry=gpd.points_from_xy(lon.ravel(), lat.ravel()), crs=counties.crs)
    joined = gpd.sjoin(points, counties[["fips", "geometry"]], predicate="within")
    member = np.zeros((len(counties), lat.size))
    member[joined["index_right"].to_numpy(), joined["cell"].to_numpy()] = 1.0
    member /= member.sum(axis=1, keepdims=True)
    centroid = counties.geometry.representative_point()
    return pd.DataFrame({"fips": counties["fips"].astype(str), "name": counties["name"], "lat": centroid.y, "lon": centroid.x}), member


def county_series(grid: bd.GridMet, member: np.ndarray, var: str, years) -> tuple[np.ndarray, np.ndarray]:
    """(days, values (days, counties)): the county mean of `var` on every day of `years`. Masked cells are left out."""
    days, values = [], []
    for year in years:
        with xr.open_dataset(grid.directory / f"{var}_{year}.nc") as dataset:
            field = dataset[next(iter(dataset.data_vars))].to_numpy().astype("float64").reshape(dataset.sizes["day"], -1)
            days.append(dataset["day"].to_numpy().astype("datetime64[D]"))
        known = np.isfinite(field)
        weight = known @ member.T
        values.append(np.divide(np.nan_to_num(field) @ member.T, weight, out=np.full(weight.shape, np.nan), where=weight > 0))
    return np.concatenate(days), np.concatenate(values)


def county_fuels(grid: bd.GridMet, member: np.ndarray) -> dict[str, np.ndarray]:
    """Fuel shares and canopy cover per county: the mean over the 1 km windows around the county's gridMET cells."""
    lon, lat = np.meshgrid(grid.lon, grid.lat)
    used = member.sum(axis=0) > 0
    codes, canopy = bd.fuel_windows(lat.ravel()[used], lon.ravel()[used], paths.STATIC_SOURCE_DIR)
    values = {**ft.fuel_fractions(codes), "canopy_cover_pct": canopy}
    out = {}
    for name, cell_values in values.items():
        known = np.isfinite(cell_values)
        weight = member[:, used] @ known
        out[name] = np.divide(member[:, used] @ np.nan_to_num(cell_values), weight, out=np.full(weight.shape, np.nan), where=weight > 0)
    return out


def assign_county(lat, lon) -> np.ndarray:
    """FIPS of the county containing each point; None outside Missouri."""
    import geopandas as gpd

    counties = gpd.read_file(COUNTIES)
    points = gpd.GeoDataFrame({"row": np.arange(len(lat))}, geometry=gpd.points_from_xy(lon, lat), crs=counties.crs)
    joined = gpd.sjoin(points, counties[["fips", "geometry"]], predicate="within").drop_duplicates("row")
    out = np.full(len(lat), None, dtype=object)
    out[joined["row"].to_numpy()] = joined["fips"].astype(str).to_numpy()
    return out


def build_panel(first_year: int, last_year: int, station_data=None) -> pd.DataFrame:
    """One row per county and day of first_year..last_year with every feature, `bi`, and no labels yet."""
    grid = bd.GridMet(paths.FIRE_ESCAPE_GRIDMET_DIR)
    counties, member = county_cells(grid)
    years = range(first_year - 1, last_year + 1)                     # the year before feeds the rain lookback
    series = {}
    for var in GRIDMET_VARS:
        days, series[var] = county_series(grid, member, var, years)
    start = int(np.searchsorted(days, np.datetime64(f"{first_year}-01-01")))
    kept = days[start:]
    n_days, n_counties = len(kept), len(counties)

    def today(var):
        return series[var][start:].ravel()

    def lagged(var):
        return series[var][start - ft.FUEL_STATE_LAG_DAYS:len(days) - ft.FUEL_STATE_LAG_DAYS].ravel()
    rain = np.lib.stride_tricks.sliding_window_view(series["pr"], ft.RAIN_LOOKBACK_DAYS + 1, axis=0)   # (days-30, counties, 31)
    rain = rain[start - ft.RAIN_LOOKBACK_DAYS:].reshape(n_days * n_counties, -1)
    date = np.repeat(kept, n_counties)
    lat, lon = np.tile(counties["lat"].to_numpy(), n_days), np.tile(counties["lon"].to_numpy(), n_days)
    fuels = {name: np.tile(values, n_days) for name, values in county_fuels(grid, member).items()}
    airport = {}
    if station_data is not None:
        per_county = [stations.at_points(station_data[0], station_data[1], np.full(n_days, row.lat), np.full(n_days, row.lon), kept)
                      for row in counties.itertuples()]
        airport = {f"stn_{name}": np.stack([values[name] for values in per_county], axis=1).ravel() for name in stations.VALUE_COLUMNS}
    stamp = pd.to_datetime(date)
    values = ft.assemble(
        tmax_c=today("tmmx") - 273.15, rh_min=today("rmin"), rh_max=today("rmax"), wind_ms=today("vs"), vpd_kpa=today("vpd"),
        srad_wm2=today("srad"), precip_window_mm=rain, fm100_prev=lagged("fm100"), fm1000_prev=lagged("fm1000"),
        erc_prev=lagged("erc"), lat_deg=lat, day_of_year=stamp.dayofyear.to_numpy(), **airport)
    values.update(fuels)                                             # county shares replace the (absent) point windows
    return pd.DataFrame({"fips": np.tile(counties["fips"].to_numpy(), n_days), "date": stamp, "year": stamp.year,
                         "month": stamp.month, **values, "bi": today("bi")})


def attach_fires(panel: pd.DataFrame, fires: pd.DataFrame) -> pd.DataFrame:
    """`acres` = the largest fire reported in the county that day (0 when none) and `fires` = how many."""
    fires = fires.assign(fips=assign_county(fires["lat"].to_numpy(), fires["lon"].to_numpy())).dropna(subset=["fips"])
    daily = fires.groupby(["fips", "date"]).agg(acres=("acres", "max"), fires=("acres", "size")).reset_index()
    out = panel.merge(daily, on=["fips", "date"], how="left")
    return out.fillna({"acres": 0.0, "fires": 0})


def attach_neris(panel: pd.DataFrame, fires: pd.DataFrame) -> pd.DataFrame:
    """Fire-department outcomes per county-day: vegetation fires, any reported at 10 acres or more, any that
    drew more than one agency, any lasting two hours or more."""
    truth = neris.outcomes(fires)
    fires = fires.assign(fips=assign_county(fires["lat"].to_numpy(), fires["lon"].to_numpy()),
                         big=truth["acres_10"].fillna(0.0), multi=truth["multi_agency"], long=truth["long_2h"]).dropna(subset=["fips"])
    daily = fires.groupby(["fips", "date"]).agg(neris_fires=("big", "size"), neris_acres_10=("big", "max"),
                                                neris_multi_agency=("multi", "max"), neris_long_2h=("long", "max")).reset_index()
    out = panel.merge(daily, on=["fips", "date"], how="left")
    return out.fillna({column: 0.0 for column in ("neris_fires", "neris_acres_10", "neris_multi_agency", "neris_long_2h")})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--neris", action="store_true", help="build the 2025-2026 test panel instead")
    args = parser.parse_args()
    station_data = bd.station_daily()
    if args.neris:
        panel = attach_neris(build_panel(*download.NERIS_YEARS, station_data), neris.collapse(neris.load(neris.default_path())))
        target = paths.FIRE_ESCAPE_COUNTY_NERIS
    else:
        fires = bd.collapse_duplicates(bd.load_fires(download.fpa_fod_sqlite()))
        panel = attach_fires(build_panel(download.FIRST_YEAR + 1, download.LAST_YEAR, station_data), fires)
        target = paths.FIRE_ESCAPE_COUNTY_DATASET
        print({"county_days": len(panel), "with_fire": int((panel.fires > 0).sum()),
               "with_10ac": int((panel.acres >= 10).sum()), "with_100ac": int((panel.acres >= 100).sum())})
    panel.to_parquet(target, index=False)
    print(target, panel.shape, "missing share:", panel[list(ft.FEATURES)].isna().mean().round(3).loc[lambda s: s > 0].to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
