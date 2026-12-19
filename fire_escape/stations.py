"""Afternoon peak wind, peak gust and minimum humidity at a point, from hourly airport observations.

gridMET's wind is the day's mean on a 4 km grid and carries no gusts, yet the afternoon peak and the
gusts are what push a fire past the first engine. The hourly ASOS/AWOS record has both, back past 1992.
A point gets the inverse-distance-squared mean of the nearest stations that reported that afternoon.

Afternoon = AFTERNOON_HOURS local standard-or-daylight time (America/Chicago), the burning period.
A METAR reports a gust only when there is one, so a day with no gust group has peak gust = peak wind.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

KT_TO_MS = 0.514444
AFTERNOON_HOURS = (10, 19)          # local hours, both included
MIN_OBSERVATIONS = 5                # fewer reports than this in the afternoon and the station-day is not used
MAX_STATIONS, MAX_DISTANCE_KM = 3, 150.0
EARTH_KM = 6371.0088
VALUE_COLUMNS = ("wind_peak_ms", "gust_peak_ms", "rh_min")
MAX_PLAUSIBLE_KT = 110.0            # a sensor fault, not weather, above this in Missouri


def daily_from_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per station and local date from observations with columns station, valid (UTC), relh,
    sknt, gust (knots; NaN where missing)."""
    local = pd.to_datetime(hourly["valid"], utc=True).dt.tz_convert("America/Chicago")
    frame = hourly.assign(date=local.dt.tz_localize(None).dt.normalize(), hour=local.dt.hour)
    frame = frame[(frame["hour"] >= AFTERNOON_HOURS[0]) & (frame["hour"] <= AFTERNOON_HOURS[1])]
    for column in ("sknt", "gust"):
        frame.loc[frame[column] > MAX_PLAUSIBLE_KT, column] = np.nan
    daily = frame.groupby(["station", "date"]).agg(observations=("sknt", "count"), wind=("sknt", "max"),
                                                   gust=("gust", "max"), rh_min=("relh", "min")).reset_index()
    daily = daily[daily["observations"] >= MIN_OBSERVATIONS]
    daily["wind_peak_ms"] = daily["wind"] * KT_TO_MS
    daily["gust_peak_ms"] = np.fmax(daily["gust"], daily["wind"]) * KT_TO_MS      # no gust group: the peak wind
    return daily[["station", "date", *VALUE_COLUMNS]].reset_index(drop=True)


def read_station_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, na_values=["M"], usecols=["station", "valid", "relh", "sknt", "gust"],
                       dtype={"station": str}, low_memory=False)


def build_daily(directory: Path, cache: Path | None = None) -> pd.DataFrame:
    """Every station CSV in `directory` reduced to station-days; cached as parquet when `cache` is given."""
    if cache is not None and cache.is_file():
        return pd.read_parquet(cache)
    parts = []
    for path in sorted(directory.glob("*.csv")):
        hourly = read_station_csv(path)
        if len(hourly):
            parts.append(daily_from_hourly(hourly))
    daily = pd.concat(parts, ignore_index=True)
    if cache is not None:
        daily.to_parquet(cache, index=False)
    return daily


def load_station_list(path: Path) -> pd.DataFrame:
    return pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))).rename(columns={"id": "station"})


def _distance_km(lat, lon, station_lat, station_lon) -> np.ndarray:
    """Haversine distance, (points, stations)."""
    p1, p2 = np.radians(np.asarray(lat))[:, None], np.radians(np.asarray(station_lat))[None, :]
    dlon = np.radians(np.asarray(station_lon))[None, :] - np.radians(np.asarray(lon))[:, None]
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def at_points(daily: pd.DataFrame, station_list: pd.DataFrame, lat, lon, date) -> dict[str, np.ndarray]:
    """VALUE_COLUMNS at each (lat, lon, date): inverse-distance-squared mean over the nearest MAX_STATIONS
    stations within MAX_DISTANCE_KM that have that value that day. NaN where none does."""
    known = station_list[station_list["station"].isin(daily["station"].unique())].reset_index(drop=True)
    column_of = {station: i for i, station in enumerate(known["station"])}
    dates = np.asarray(date, dtype="datetime64[D]")
    wanted_days = np.unique(dates)
    row_of = {day: i for i, day in enumerate(wanted_days)}
    use = daily[daily["station"].isin(column_of)]
    day_values = use["date"].to_numpy().astype("datetime64[D]")
    in_days = np.isin(day_values, wanted_days)
    use, day_values = use[in_days], day_values[in_days]
    rows = np.array([row_of[day] for day in day_values], dtype=int)
    columns = use["station"].map(column_of).to_numpy()
    distance = _distance_km(lat, lon, known["lat"], known["lon"])
    point_rows = np.array([row_of[day] for day in dates], dtype=int)
    out = {}
    for name in VALUE_COLUMNS:
        table = np.full((len(wanted_days), len(known)), np.nan)
        table[rows, columns] = use[name].to_numpy()
        values = table[point_rows]                                         # (points, stations)
        reach = np.where(np.isfinite(values) & (distance <= MAX_DISTANCE_KM), distance, np.inf)
        nearest = np.argsort(reach, axis=1)[:, :MAX_STATIONS]
        d = np.take_along_axis(reach, nearest, axis=1)
        v = np.take_along_axis(values, nearest, axis=1)
        weight = np.where(np.isfinite(d), 1.0 / np.maximum(d, 1.0) ** 2, 0.0)
        total = weight.sum(axis=1)
        out[name] = np.divide((weight * np.nan_to_num(v)).sum(axis=1), total, out=np.full(total.shape, np.nan), where=total > 0)
    return out
