"""Fill cumulative HRRR rainfall for the five targeted historical forecast windows."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import hashlib

import eccodes as ec
import numpy as np
import pandas as pd
import requests


def fetch(root, path, reference, sites):
    destination = root / f"{path.stem}.parquet"
    if destination.exists():
        return
    frame = pd.read_parquet(path)
    lead = int(frame.lead_hours.iloc[0])
    url = frame.source_url.iloc[0].replace(
        "https://noaa-hrrr-bdp-pds.s3.amazonaws.com", "https://storage.googleapis.com/high-resolution-rapid-refresh")
    response = requests.get(url + ".idx", timeout=30)
    response.raise_for_status()
    entries = [s.split(":") for s in response.text.splitlines()]
    indices = [i for i, e in enumerate(entries) if e[3:6] == ["APCP", "surface", f"0-{lead} hour acc fcst"]]
    if len(indices) != 1:
        raise RuntimeError(f"Missing unique cumulative APCP at {path.stem}")
    i = indices[0]
    start, end = int(entries[i][1]), int(entries[i+1][1]) - 1
    if not 0 < end - start < 10_000_000:
        raise RuntimeError("Unexpected APCP range")
    response = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
    if response.status_code != 206 or len(response.content) != end-start+1:
        raise RuntimeError("Invalid APCP range response")
    gid = ec.codes_new_from_message(response.content)
    try:
        valid = frame.valid_utc.iloc[0]
        if (ec.codes_get(gid, "md5GridSection") != reference
                or ec.codes_get(gid, "validityDate") != int(valid.strftime("%Y%m%d"))
                or ec.codes_get(gid, "validityTime") != valid.hour * 100
                or ec.codes_get(gid, "units") != "kg m**-2"):
            raise RuntimeError("APCP grid, timestamp or unit mismatch")
        frame = frame.merge(sites, on=["latitude", "longitude"], validate="many_to_one")
        values = ec.codes_get_double_elements(gid, "values", frame.rain_grid_index.tolist())
        frame["forecast_rain_mm"] = np.where(frame.rain_grid_km < 5, values, np.nan)
        frame["rain_sha256"] = hashlib.sha256(response.content).hexdigest()
        frame["rain_source_url"] = url
        frame["rain_byte_range"] = f"{start}-{end}"
    finally:
        ec.codes_release(gid)
    columns = ["stid", "cycle_utc", "valid_utc", "forecast_rain_mm", "rain_sha256", "rain_source_url", "rain_byte_range"]
    frame[columns].to_parquet(destination.with_suffix(".tmp"), index=False)
    destination.with_suffix(".tmp").replace(destination)
    print(path.stem, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--grid-reference", required=True, type=Path)
    args = parser.parse_args()
    directory = args.root / "targeted-rain"
    directory.mkdir(exist_ok=True)
    files = sorted((args.root / "targeted-hrrr").glob("*.parquet"))
    sites = pd.concat([pd.read_parquet(f, columns=["latitude", "longitude"]) for f in files]).drop_duplicates()
    with args.grid_reference.open("rb") as stream:
        gid = ec.codes_grib_new_from_file(stream)
        try:
            reference = ec.codes_get(gid, "md5GridSection")
            near = ec.codes_grib_find_nearest_multiple(gid, False, sites.latitude.tolist(), sites.longitude.tolist())
            sites = sites.assign(rain_grid_index=[n.index for n in near], rain_grid_km=[n.distance for n in near])
        finally:
            ec.codes_release(gid)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for future in as_completed([pool.submit(fetch, directory, f, reference, sites) for f in files]):
            future.result()
    result = pd.concat([pd.read_parquet(f) for f in sorted(directory.glob("*.parquet"))], ignore_index=True)
    result.to_parquet(args.root / "targeted-forecast-rain.parquet", index=False)
