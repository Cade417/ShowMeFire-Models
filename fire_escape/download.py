"""Fetch the two public sources fire_escape trains on. Neither needs an account.

- FPA-FOD (Short, K.C. 2022, Spatial wildfire occurrence data for the United States, 1992-2020, 6th ed.,
  USFS Research Data Archive RDS-2013-0009.6): every reported wildfire with its discovery date, location,
  cause and FINAL size. One SQLite archive, about 225 MB.
- gridMET (Abatzoglou 2013): daily 4 km surface weather and NFDRS fuel moisture, 1979 to now. Fetched as
  Missouri subsets through the THREDDS NetCDF Subset Service, one file per variable and year.
- Hourly airport observations (ASOS/AWOS) from the Iowa Environmental Mesonet archive: sustained wind,
  gust, humidity and temperature at every Missouri station. gridMET's wind is a daily mean with no gusts;
  these give the afternoon peak. One CSV per station.

    python -m fire_escape.download            # everything, skipping files already present
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paths

FPA_FOD_URL = "https://www.fs.usda.gov/rds/archive/products/RDS-2013-0009.6/RDS-2013-0009.6_Data_Format4_SQLITE.zip"
GRIDMET_NCSS = "http://thredds.northwestknowledge.net:8080/thredds/ncss/MET/{var}/{var}_{year}.nc"
# Missouri plus a margin of a few cells.
BBOX = {"north": 40.9, "south": 35.7, "west": -96.1, "east": -88.8}
# tmmx/tmmn K, rmin/rmax %, vs m/s (daily mean, 10 m), vpd kPa, pr mm, srad W/m2 (daily mean),
# fm100/fm1000 %, erc and bi NFDRS fuel model G.
VARIABLES = ("tmmx", "tmmn", "rmin", "rmax", "vs", "vpd", "pr", "srad", "fm100", "fm1000", "erc", "bi")
FIRST_YEAR, LAST_YEAR = 1991, 2020      # FPA-FOD starts in 1992; 1991 gives the antecedent-rain lookback
# The NERIS fire-department records used as an independent test (fire_escape/neris.py) start in mid 2025.
NERIS_YEARS = (2025, 2026)
YEARS = (*range(FIRST_YEAR, LAST_YEAR + 1), NERIS_YEARS[0] - 1, *NERIS_YEARS)   # the year before each span feeds the rain lookback
IEM_NETWORK = "https://mesonet.agron.iastate.edu/geojson/network/MO_ASOS.geojson"
IEM_REQUEST = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
STATION_PERIODS = ((FIRST_YEAR + 1, LAST_YEAR), (NERIS_YEARS[0], NERIS_YEARS[-1]))
HEADERS = {"User-Agent": "Mozilla/5.0 (ShowMeFire model-training)"}


def fpa_fod_zip() -> Path:
    return paths.FIRE_ESCAPE_SOURCE_DIR / "fpa_fod.zip"


def fpa_fod_sqlite() -> Path:
    return paths.FIRE_ESCAPE_SOURCE_DIR / "fpa_fod.sqlite"


def gridmet_file(var: str, year: int) -> Path:
    return paths.FIRE_ESCAPE_GRIDMET_DIR / f"{var}_{year}.nc"


def stations_dir() -> Path:
    return paths.FIRE_ESCAPE_SOURCE_DIR / "stations"


def station_list() -> Path:
    return stations_dir() / "stations.json"


def station_file(station: str, period) -> Path:
    return stations_dir() / f"{station}_{period[0]}_{period[1]}.csv"


def _stream(url: str, target: Path, params=None, timeout: int = 600) -> None:
    """Download to a .part file and rename, so an interrupted file is never mistaken for a whole one."""
    part = target.with_suffix(target.suffix + ".part")
    with requests.get(url, params=params, headers=HEADERS, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with open(part, "wb") as handle:
            for chunk in response.iter_content(1 << 20):
                handle.write(chunk)
    part.replace(target)


def fetch_fpa_fod() -> Path:
    sqlite = fpa_fod_sqlite()
    if sqlite.is_file():
        return sqlite
    if not fpa_fod_zip().is_file():
        _stream(FPA_FOD_URL, fpa_fod_zip(), timeout=1800)
    with zipfile.ZipFile(fpa_fod_zip()) as archive:
        member = next(name for name in archive.namelist() if name.lower().endswith(".sqlite"))
        with archive.open(member) as source, open(sqlite.with_suffix(".part"), "wb") as handle:
            while chunk := source.read(1 << 22):
                handle.write(chunk)
    sqlite.with_suffix(".part").replace(sqlite)
    return sqlite


def fetch_gridmet(var: str, year: int, attempts: int = 4) -> str:
    target = gridmet_file(var, year)
    if target.is_file():
        return "present"
    params = {"var": "all", **BBOX, "horizStride": 1, "accept": "netcdf",
              "time_start": f"{year}-01-01T00:00:00Z", "time_end": f"{year}-12-31T23:59:59Z"}
    error = None
    for _ in range(attempts):
        try:
            _stream(GRIDMET_NCSS.format(var=var, year=year), target, params)
            return "fetched"
        except requests.RequestException as exc:
            error = exc
    return f"FAILED {error}"


def fetch_station_list() -> list[dict]:
    """[{id, lat, lon, name}] for every Missouri ASOS/AWOS station the archive knows."""
    import json

    if not station_list().is_file():
        response = requests.get(IEM_NETWORK, headers=HEADERS, timeout=120)
        response.raise_for_status()
        rows = [{"id": feature["properties"]["sid"], "name": feature["properties"]["sname"],
                 "lon": feature["geometry"]["coordinates"][0], "lat": feature["geometry"]["coordinates"][1]}
                for feature in response.json()["features"]]
        station_list().write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return json.loads(station_list().read_text(encoding="utf-8"))


def fetch_station(station: str, period, attempts: int = 4) -> str:
    """Routine hourly and special observations, UTC, knots / percent / deg F, 'M' for missing."""
    import time

    target = station_file(station, period)
    if target.is_file():
        return "present"
    params = [("station", station), ("data", "tmpf"), ("data", "relh"), ("data", "sknt"), ("data", "gust"),
              ("year1", period[0]), ("month1", 1), ("day1", 1), ("year2", period[1] + 1), ("month2", 1), ("day2", 1),
              ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"),
              ("report_type", 3), ("report_type", 4)]
    error = None
    for attempt in range(attempts):
        try:
            _stream(IEM_REQUEST, target, params, timeout=1800)
            return "fetched"
        except requests.RequestException as exc:
            error = exc
            time.sleep(20 * (attempt + 1))      # the archive asks clients to back off
    return f"FAILED {error}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-fpa-fod", action="store_true")
    parser.add_argument("--skip-stations", action="store_true")
    args = parser.parse_args()
    paths.FIRE_ESCAPE_GRIDMET_DIR.mkdir(parents=True, exist_ok=True)
    if not args.skip_fpa_fod:
        print("FPA-FOD:", fetch_fpa_fod(), flush=True)
    jobs = [(var, year) for var in VARIABLES for year in YEARS]
    failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for (var, year), status in zip(jobs, pool.map(lambda job: fetch_gridmet(*job), jobs)):
            failed += status.startswith("FAILED")
            if status != "present":
                print(f"gridMET {var} {year}: {status}", flush=True)
    print(f"gridMET: {len(jobs) - failed} of {len(jobs)} files present", flush=True)
    if not args.skip_stations:
        stations_dir().mkdir(parents=True, exist_ok=True)
        station_jobs = [(row["id"], period) for row in fetch_station_list() for period in STATION_PERIODS]
        for station, period in station_jobs:                 # one at a time: the archive is a shared public service
            status = fetch_station(station, period)
            failed += status.startswith("FAILED")
            if status != "present":
                print(f"station {station} {period[0]}-{period[1]}: {status}", flush=True)
        print(f"stations: {len(station_jobs)} files requested", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
