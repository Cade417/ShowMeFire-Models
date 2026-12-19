"""One row per Missouri wildfire, 1992-2020: its final size and the feature vector of its discovery day.

    python -m fire_escape.build_dataset

Labels: FPA-FOD `Fires`, STATE = 'MO'. The same fire reported by two agencies is collapsed (same discovery
day, within DEDUP_RADIUS_KM; the larger size is kept), as risk_fusion.labels does for its export.
Weather: the gridMET cell containing the discovery point. Fuels: LANDFIRE FBFM40 and canopy cover within
about 1 km of it (the static source rasters this repo already holds).

Known limits of the labels, which no feature can repair:
- FPA-FOD only holds fires somebody reported, and how completely small fires were reported changes from
  year to year (136 Missouri fires in 2008, 1,956 in 2018). A year that kept only the bigger fires looks
  like a year when fires escaped more often.
- Final size reflects the response as well as the weather.
- Discovery points can be a section centroid, and the fuel map is one recent LANDFIRE release applied to
  every year.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paths
from fire_escape import download
from fire_escape import features as ft
from fire_escape import stations

DEDUP_RADIUS_KM = 2.0
EPOCH = np.datetime64(f"{download.FIRST_YEAR}-01-01")
FUEL_WINDOW_PIXELS = 17            # each side of the point: 35 x 35 pixels of 30 m, about 1 km square
KM_PER_DEG_LAT = 111.2


def load_fires(sqlite_path: Path) -> pd.DataFrame:
    query = ("select FOD_ID as fod_id, FIRE_YEAR as year, DISCOVERY_DOY as doy, FIRE_SIZE as acres, LATITUDE as lat, "
             "LONGITUDE as lon, NWCG_REPORTING_AGENCY as agency, NWCG_GENERAL_CAUSE as cause from Fires where STATE = 'MO'")
    with sqlite3.connect(sqlite_path) as connection:
        fires = pd.read_sql_query(query, connection)
    fires = fires.dropna(subset=["year", "doy", "acres", "lat", "lon"])
    fires["date"] = pd.to_datetime(fires["year"].astype(int).astype(str) + "-01-01") + pd.to_timedelta(fires["doy"] - 1, unit="D")
    fires["month"] = fires["date"].dt.month
    return fires.sort_values(["date", "fod_id"]).reset_index(drop=True)


def collapse_duplicates(fires: pd.DataFrame, radius_km: float = DEDUP_RADIUS_KM) -> pd.DataFrame:
    """Keep the largest of the reports of one day that lie within `radius_km` of each other (chained)."""
    keep = np.ones(len(fires), dtype=bool)
    x = fires["lon"].to_numpy() * KM_PER_DEG_LAT * np.cos(np.radians(38.3))
    y = fires["lat"].to_numpy() * KM_PER_DEG_LAT
    acres = fires["acres"].to_numpy()
    for rows in fires.groupby("date").indices.values():
        if len(rows) < 2:
            continue
        parent = list(range(len(rows)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b in cKDTree(np.c_[x[rows], y[rows]]).query_pairs(radius_km):
            parent[find(a)] = find(b)
        best: dict[int, int] = {}
        for i, row in enumerate(rows):
            root = find(i)
            if root not in best or acres[row] > acres[best[root]]:
                best[root] = row
        keep[rows] = False
        keep[list(best.values())] = True
    return fires[keep].reset_index(drop=True)


class GridMet:
    """Point samples from the yearly Missouri subsets: value of `var` at (cell, day + offset)."""

    def __init__(self, directory: Path):
        self.directory = directory
        with xr.open_dataset(directory / f"pr_{download.FIRST_YEAR}.nc") as first:
            self.lat, self.lon = first["lat"].to_numpy(), first["lon"].to_numpy()

    def cells(self, lat, lon):
        """(row, column, inside) of the cell containing each point."""
        row = np.rint((self.lat[0] - np.asarray(lat)) / (self.lat[0] - self.lat[1])).astype(int)
        col = np.rint((np.asarray(lon) - self.lon[0]) / (self.lon[1] - self.lon[0])).astype(int)
        inside = (row >= 0) & (row < self.lat.size) & (col >= 0) & (col < self.lon.size)
        return row, col, inside

    def sample(self, var: str, row, col, day, offsets) -> np.ndarray:
        """(points, len(offsets)) float array; NaN where the day falls outside the files or the cell is masked."""
        offsets = np.asarray(offsets)
        wanted = (np.asarray(day, dtype="datetime64[D]")[:, None] + offsets[None, :]).astype("datetime64[D]")
        out = np.full(wanted.shape, np.nan)
        years = wanted.astype("datetime64[Y]").astype(int) + 1970
        for year in np.unique(years):
            path = self.directory / f"{var}_{year}.nc"
            if not path.is_file():
                continue
            with xr.open_dataset(path) as dataset:
                values = dataset[next(iter(dataset.data_vars))].to_numpy().astype("float32")
                first_day = dataset["day"].to_numpy()[0].astype("datetime64[D]")
            in_year = years == year
            index = (wanted[in_year] - first_day).astype(int)
            points = np.broadcast_to(np.arange(wanted.shape[0])[:, None], wanted.shape)[in_year]
            ok = (index >= 0) & (index < values.shape[0])
            picked = np.full(index.shape, np.nan)
            picked[ok] = values[index[ok], row[points[ok]], col[points[ok]]]
            out[in_year] = picked
        return out


def fuel_windows(lat, lon, source_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """FBFM40 codes (points, pixels) and mean canopy cover (points,) around each point; -9999 / NaN off the raster."""
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window

    size = 2 * FUEL_WINDOW_PIXELS + 1
    codes = np.full((len(lat), size * size), -9999, dtype="int16")
    canopy = np.full(len(lat), np.nan)
    with rasterio.open(source_dir / "fbfm40.tif") as fuel, rasterio.open(source_dir / "canopy_cover.tif") as cover:
        xs, ys = transform("EPSG:4326", fuel.crs, list(map(float, lon)), list(map(float, lat)))
        for i, (x, y) in enumerate(zip(xs, ys)):
            r, c = fuel.index(x, y)
            if not (FUEL_WINDOW_PIXELS <= r < fuel.height - FUEL_WINDOW_PIXELS and FUEL_WINDOW_PIXELS <= c < fuel.width - FUEL_WINDOW_PIXELS):
                continue
            window = Window(c - FUEL_WINDOW_PIXELS, r - FUEL_WINDOW_PIXELS, size, size)
            codes[i] = fuel.read(1, window=window).ravel()
            tree = cover.read(1, window=window).astype(float)
            tree[tree < 0] = np.nan
            canopy[i] = np.nanmean(tree) if np.isfinite(tree).any() else np.nan
    return codes, canopy


def station_daily() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(station-days, station list) from the downloaded hourly archive, or None when it is not there."""
    if not download.station_list().is_file():
        return None
    return (stations.build_daily(download.stations_dir(), paths.FIRE_ESCAPE_DIR / "station_days.parquet"),
            stations.load_station_list(download.station_list()))


def featurize(fires: pd.DataFrame, gridmet_dir: Path, static_dir: Path, station_data=None) -> tuple[pd.DataFrame, dict]:
    """`fires` (columns lat, lon, date, doy) with every feature attached, plus `bi` and `tmin_c`. Rows
    outside the gridMET subset or without weather are dropped; the summary counts them."""
    summary = {}
    grid = GridMet(gridmet_dir)
    row, col, inside = grid.cells(fires["lat"], fires["lon"])
    fires, row, col = fires[inside].reset_index(drop=True), row[inside], col[inside]
    day = fires["date"].to_numpy().astype("datetime64[D]")
    airport = ({} if station_data is None else
               {f"stn_{name}": values for name, values in
                stations.at_points(station_data[0], station_data[1], fires["lat"].to_numpy(), fires["lon"].to_numpy(), day).items()})

    def today(var):
        return grid.sample(var, row, col, day, (0,))[:, 0]

    def previous(var):
        return grid.sample(var, row, col, day, (-ft.FUEL_STATE_LAG_DAYS,))[:, 0]
    codes, canopy = fuel_windows(fires["lat"].to_numpy(), fires["lon"].to_numpy(), static_dir)
    values = ft.assemble(
        tmax_c=today("tmmx") - 273.15, rh_min=today("rmin"), rh_max=today("rmax"), wind_ms=today("vs"),
        vpd_kpa=today("vpd"), srad_wm2=today("srad"),
        precip_window_mm=grid.sample("pr", row, col, day, np.arange(-ft.RAIN_LOOKBACK_DAYS, 1)),
        fm100_prev=previous("fm100"), fm1000_prev=previous("fm1000"), erc_prev=previous("erc"),
        lat_deg=fires["lat"].to_numpy(), day_of_year=fires["doy"].to_numpy(),
        fbfm40_window=codes, canopy_cover_pct=canopy, **airport)
    frame = fires.assign(**values, bi=today("bi"), tmin_c=today("tmmn") - 273.15)
    weather_missing = frame[["tmax_c", "rh_min", "wind_ms"]].isna().any(axis=1)
    summary.update({"outside_grid": int((~inside).sum()), "without_weather": int(weather_missing.sum())})
    frame = frame[~weather_missing].reset_index(drop=True)
    summary["rows"] = int(len(frame))
    summary["with_airport_wind"] = int(frame["stn_wind_peak_ms"].notna().sum())
    return frame, summary


def build(sqlite_path: Path, gridmet_dir: Path, static_dir: Path, station_data=None) -> tuple[pd.DataFrame, dict]:
    reported = load_fires(sqlite_path)
    fires = collapse_duplicates(reported)
    frame, summary = featurize(fires, gridmet_dir, static_dir, station_data)
    return frame, {"reported": int(len(reported)), "after_duplicates": int(len(fires)), **summary}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=paths.FIRE_ESCAPE_DATASET)
    args = parser.parse_args()
    frame, summary = build(download.fpa_fod_sqlite(), paths.FIRE_ESCAPE_GRIDMET_DIR, paths.STATIC_SOURCE_DIR, station_daily())
    frame.to_parquet(args.out, index=False)
    print(summary)
    print(frame[list(ft.FEATURES)].describe().T[["count", "mean", "min", "max"]].round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
