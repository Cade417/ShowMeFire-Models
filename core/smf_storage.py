"""ShowMeFire archive format: ordinary NetCDF, smaller. Weather variables are stored as int16 with a per-variable step
(storage_precision.json) via the standard CF scale_factor/add_offset, plus shuffle + zlib. Any NetCDF reader (xarray included)
decodes it automatically. A variable that is unlisted, not floating point, or too wide for int16 at its step is written
losslessly (zlib only).

`write_archive` never overwrites its input; `verify_roundtrip` proves every value is within half a step before a caller
is allowed to drop the original."""
import json
from pathlib import Path

import numpy as np
import xarray as xr

PRECISION_PATH = Path(__file__).with_name("storage_precision.json")
INT16_SPAN = 65534          # usable codes; -32768 stays reserved for _FillValue (NaN)
ZLIB_LEVEL = 6


def load_precision(path=None):
    data = json.loads(Path(path or PRECISION_PATH).read_text(encoding="utf-8"))
    return {k: float(v) for k, v in data.items() if not k.startswith("_")}


def variable_encoding(name, array, precision):
    """The NetCDF encoding for one variable: packed int16 when allowed, else lossless zlib."""
    base = {"zlib": True, "complevel": ZLIB_LEVEL, "shuffle": True}
    step = precision.get(name)
    if not step or not np.issubdtype(array.dtype, np.floating):
        return base
    values = np.asarray(array)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return base
    low, high = float(finite.min()), float(finite.max())
    if (high - low) / step > INT16_SPAN - 2:
        return base                                          # does not fit at this step: keep exact
    return {**base, "dtype": "int16", "scale_factor": step, "add_offset": low + (high - low) / 2, "_FillValue": -32768}


def write_archive(ds, path, precision=None):
    """Write `ds` in the packed format. Returns {"bytes": size, "packed": [...], "lossless": [...]}."""
    precision = load_precision() if precision is None else precision
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    encoding, packed, lossless = {}, [], []
    for name, var in ds.data_vars.items():
        enc = variable_encoding(name, var.values, precision)
        encoding[name] = enc
        (packed if "scale_factor" in enc else lossless).append(name)
    clean = ds.copy()
    for name in clean.data_vars:
        clean[name].encoding = {}                            # never inherit a source file's packing; coordinates keep their time units
    for name, coord in clean.coords.items():
        if coord.dtype.kind == "f" and coord.size > 1:       # 2-D latitude/longitude are most of a small file: compress, exactly
            encoding[name] = {"zlib": True, "complevel": ZLIB_LEVEL, "shuffle": True}
    clean.attrs["smf_storage"] = "packed-v1: int16 scale/offset + shuffle + zlib; max error = step / 2"
    clean.to_netcdf(tmp, encoding=encoding)
    tmp.replace(out)
    return {"bytes": out.stat().st_size, "packed": packed, "lossless": lossless}


def verify_roundtrip(original, written, precision=None):
    """Compare a source dataset to the file written from it. Returns a list of problems (empty = every value is within
    half its step, NaNs sit in the same places, and coordinates are identical)."""
    precision = load_precision() if precision is None else precision
    problems = []
    with xr.open_dataset(written) as back:
        if set(original.data_vars) != set(back.data_vars):
            return [f"variables differ: {sorted(set(original.data_vars) ^ set(back.data_vars))}"]
        for name in original.coords:
            if name in back.coords and not np.array_equal(np.asarray(original[name]), np.asarray(back[name]), equal_nan=original[name].dtype.kind == "f"):
                problems.append(f"coordinate {name} changed")
        for name, var in original.data_vars.items():
            a, b = np.asarray(var.values), np.asarray(back[name].values)
            if a.shape != b.shape:
                problems.append(f"{name}: shape {a.shape} -> {b.shape}")
                continue
            if a.dtype.kind in "fc":
                if not np.array_equal(np.isnan(a), np.isnan(b)):
                    problems.append(f"{name}: NaN positions changed")
                    continue
                packed = back[name].encoding.get("dtype") == np.dtype("int16") and name in precision
                allowed = precision[name] / 2 * 1.001 if packed else 0.0
                both = ~np.isnan(a)
                error = float(np.max(np.abs(a[both].astype("float64") - b[both].astype("float64")))) if both.any() else 0.0
                if error > allowed:
                    problems.append(f"{name}: max error {error:.6g} > allowed {allowed:.6g}")
            elif not np.array_equal(a, b):
                problems.append(f"{name}: values changed")
    return problems
