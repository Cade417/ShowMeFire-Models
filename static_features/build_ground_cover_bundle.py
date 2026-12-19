"""Build the immutable ``ground_cover_static`` bundle (480 m land cover + fuel shares).

See api/docs/ground_cover_product_plan.md sections 5 and 6.

Inputs are 30 m rasters (NLCD class, LANDFIRE FBFM40, canopy cover, canopy height) listed in
``$SMF_DATA_ROOT/static/source/source_manifest.json``.  Each is warped (nearest for categorical,
average for continuous) onto a 30 m master grid in EPSG:5070 whose origin is a multiple of 480 m,
then every 16 x 16 block of 30 m pixels becomes one 480 m cell.  Layers are read tile by tile, so
memory stays bounded regardless of domain size.

Conventions (deliberate, recorded in the manifest):
* Each share set is a percentage of that layer's *own* valid 30 m pixels, so it sums to exactly 100
  wherever the layer has any valid pixel (largest-remainder rounding).  Nodata is never counted as
  "other".  A cell with no valid pixel in a layer has all zeros for that layer.
* ``valid_pct`` is the percentage of the cell's 30 m pixels valid in ALL four inputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyproj
import rasterio
import xarray as xr
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths  # noqa: E402
from static_features.fire_behavior_schema import sha256_file  # noqa: E402

import hashlib  # noqa: E402

GC_SCHEMA_VERSION = 1
CELL_M = 480
BLOCK = 16  # 30 m pixels per cell side
PIXEL_M = CELL_M // BLOCK
CRS_EPSG = 5070
BBOX = (-96.8, -88.1, 34.8, 41.8)  # west, east, south, north (same as build_fire_behavior_bundle)
MAX_BUNDLE_BYTES = 100 * 1024 * 1024

# Group lists: (variable name, label).  Order is the group id used in the lookup tables.
NLCD_GROUPS = [
    ("nlcd_water_pct", "Water"),
    ("nlcd_developed_pct", "Developed"),
    ("nlcd_barren_pct", "Barren"),
    ("nlcd_forest_pct", "Forest"),
    ("nlcd_shrub_pct", "Shrub"),
    ("nlcd_grass_pct", "Grassland"),
    ("nlcd_pasture_pct", "Pasture/hay"),
    ("nlcd_crops_pct", "Cultivated crops"),
    ("nlcd_wetlands_pct", "Wetlands"),
    ("nlcd_other_pct", "Other"),
]
NLCD_CODE_TO_GROUP = {11: 0, 21: 1, 22: 1, 23: 1, 24: 1, 31: 2, 41: 3, 42: 3, 43: 3, 52: 4,
                      71: 5, 81: 6, 82: 7, 90: 8, 95: 8}
NLCD_OTHER = len(NLCD_GROUPS) - 1

FBFM_GROUPS = [
    ("fbfm_nb_developed_pct", "Developed"),
    ("fbfm_nb_snow_pct", "Snow and ice"),
    ("fbfm_nb_cropland_pct", "Cropland"),
    ("fbfm_nb_water_pct", "Water"),
    ("fbfm_nb_bare_pct", "Bare ground"),
    ("fbfm_grass_pct", "Grass"),
    ("fbfm_grass_shrub_pct", "Grass and shrub"),
    ("fbfm_shrub_pct", "Shrub"),
    ("fbfm_timber_understory_pct", "Timber with understory"),
    ("fbfm_timber_litter_pct", "Timber litter"),
    ("fbfm_slash_pct", "Slash and blowdown"),
    ("fbfm_other_pct", "Other"),
]
FBFM_OTHER = len(FBFM_GROUPS) - 1
_FBFM_RANGES = [(91, 91, 0), (92, 92, 1), (93, 93, 2), (98, 98, 3), (99, 99, 4), (101, 109, 5),
                (121, 124, 6), (141, 149, 7), (161, 165, 8), (181, 189, 9), (201, 204, 10)]

CONTINUOUS_VARS = ["canopy_cover_mean_pct", "canopy_height_mean_m", "valid_pct"]
ALL_VARS = ([n for n, _ in NLCD_GROUPS] + [n for n, _ in FBFM_GROUPS]
            + ["fbfm40_mode"] + CONTINUOUS_VARS)
MODE_FILL = -9999
# LANDFIRE canopy height is stored in metres x 10 (measured: max 390 over central Missouri, which is
# 39 m).  source_manifest.json labels it "m", so convert here.  Recorded in the bundle manifest.
CANOPY_HEIGHT_SCALE = 0.1
SUM_TOLERANCE = 1


def _lut(size, mapping, default):
    lut = np.full(size, default, dtype=np.uint8)
    for code, group in mapping.items():
        lut[code] = group
    return lut


NLCD_LUT = _lut(256, NLCD_CODE_TO_GROUP, NLCD_OTHER)
FBFM_LUT = _lut(256, {c: g for lo, hi, g in _FBFM_RANGES for c in range(lo, hi + 1)}, FBFM_OTHER)


# --------------------------------------------------------------------------- aggregation core
def percent_shares(counts: np.ndarray) -> np.ndarray:
    """(K, ny, nx) integer counts -> uint8 percentages summing to exactly 100 (largest remainder).

    Cells whose counts are all zero stay all zero.
    """
    counts = counts.astype(np.int64)
    total = counts.sum(axis=0)
    safe = np.where(total > 0, total, 1)
    scaled = counts * 100
    base = scaled // safe
    remainder_num = scaled % safe
    missing = np.where(total > 0, 100 - base.sum(axis=0), 0)
    order = np.argsort(-remainder_num, axis=0, kind="stable")
    rank = np.argsort(order, axis=0, kind="stable")
    base = base + (rank < missing[None])
    return base.astype(np.uint8)


def _blocks(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    if h % BLOCK or w % BLOCK:
        raise ValueError(f"tile shape {a.shape} is not a multiple of {BLOCK}")
    return a.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK)


def _group_counts(ids: np.ndarray, valid: np.ndarray, n_groups: int) -> np.ndarray:
    blocks, vblocks = _blocks(ids), _blocks(valid)
    return np.stack([((blocks == k) & vblocks).sum(axis=(1, 3)) for k in range(n_groups)])


def aggregate_tile(nlcd, fbfm, cover, height):
    """Aggregate one tile of 30 m arrays (shape multiple of 16) into 480 m cell arrays.

    ``nlcd`` and ``fbfm`` are float arrays with NaN for nodata (integer codes otherwise);
    ``cover`` is percent and ``height`` metres, NaN for nodata.  Returns a dict keyed by variable.
    """
    nlcd_ok = np.isfinite(nlcd) & (nlcd >= 1) & (nlcd <= 255) & (nlcd < 250)
    fbfm_ok = np.isfinite(fbfm) & (fbfm >= 1) & (fbfm <= 255)
    cover_ok = np.isfinite(cover) & (cover >= 0) & (cover <= 100)
    height_ok = np.isfinite(height) & (height >= 0)

    nlcd_codes = np.where(nlcd_ok, nlcd, 0).astype(np.int64)
    fbfm_codes = np.where(fbfm_ok, fbfm, 0).astype(np.int64)
    out = {}
    nlcd_counts = _group_counts(NLCD_LUT[nlcd_codes], nlcd_ok, len(NLCD_GROUPS))
    for (name, _), share in zip(NLCD_GROUPS, percent_shares(nlcd_counts)):
        out[name] = share
    fbfm_counts = _group_counts(FBFM_LUT[fbfm_codes], fbfm_ok, len(FBFM_GROUPS))
    for (name, _), share in zip(FBFM_GROUPS, percent_shares(fbfm_counts)):
        out[name] = share

    # Most common FBFM40 code per cell (ties -> lowest code).
    fb, fv = _blocks(fbfm_codes), _blocks(fbfm_ok)
    best = np.zeros(fb.shape[0:3:2], dtype=np.int64)
    mode = np.full(best.shape, MODE_FILL, dtype=np.int16)
    for code in np.unique(fbfm_codes[fbfm_ok]):
        count = ((fb == code) & fv).sum(axis=(1, 3))
        better = count > best
        mode[better] = code
        best = np.where(better, count, best)
    out["fbfm40_mode"] = mode

    def mean(values, ok):
        v, o = _blocks(np.where(ok, values, 0.0)), _blocks(ok)
        n = o.sum(axis=(1, 3))
        return np.where(n > 0, v.sum(axis=(1, 3), dtype=np.float64) / np.maximum(n, 1), np.nan), n

    out["canopy_cover_mean_pct"], _ = mean(cover, cover_ok)
    out["canopy_height_mean_m"], _ = mean(height, height_ok)
    all_ok = nlcd_ok & fbfm_ok & cover_ok & height_ok
    out["valid_pct"] = np.rint(_blocks(all_ok).sum(axis=(1, 3)) * 100.0 / (BLOCK * BLOCK)).astype(np.uint8)
    return out


# ------------------------------------------------------------------------------------ grid / IO
@dataclass(frozen=True)
class Grid:
    x0: float  # west edge, multiple of CELL_M
    y1: float  # north edge, multiple of CELL_M
    ncols: int
    nrows: int

    @property
    def crs(self):
        return rasterio.CRS.from_epsg(CRS_EPSG)

    @property
    def master_transform(self):
        return Affine(PIXEL_M, 0, self.x0, 0, -PIXEL_M, self.y1)

    @property
    def x_centres(self):
        return self.x0 + (np.arange(self.ncols) + 0.5) * CELL_M

    @property
    def y_centres(self):
        return self.y1 - (np.arange(self.nrows) + 0.5) * CELL_M


def grid_for_bbox(bbox=BBOX) -> Grid:
    west, east, south, north = bbox
    t = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{CRS_EPSG}", always_xy=True)
    lons = np.concatenate([np.linspace(west, east, 200), np.linspace(west, east, 200),
                           np.full(200, west), np.full(200, east)])
    lats = np.concatenate([np.full(200, south), np.full(200, north),
                           np.linspace(south, north, 200), np.linspace(south, north, 200)])
    x, y = t.transform(lons, lats)
    x0 = np.floor(x.min() / CELL_M) * CELL_M
    x1 = np.ceil(x.max() / CELL_M) * CELL_M
    y0 = np.floor(y.min() / CELL_M) * CELL_M
    y1 = np.ceil(y.max() / CELL_M) * CELL_M
    return Grid(float(x0), float(y1), int((x1 - x0) // CELL_M), int((y1 - y0) // CELL_M))


def grid_fingerprint(x, y, crs_wkt: str) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(x, dtype="float64").tobytes())
    digest.update(np.asarray(y, dtype="float64").tobytes())
    digest.update(crs_wkt.encode())
    digest.update(f"gc_schema={GC_SCHEMA_VERSION};cell={CELL_M}".encode())
    return digest.hexdigest()


class Layer:
    """One source raster presented on the master 30 m grid (via WarpedVRT)."""

    def __init__(self, path: Path, grid: Grid, resampling: Resampling):
        self._src = rasterio.open(path)
        nodata = self._src.nodata
        self._vrt = WarpedVRT(
            self._src, crs=grid.crs, transform=grid.master_transform,
            width=grid.ncols * BLOCK, height=grid.nrows * BLOCK, resampling=resampling,
            src_nodata=nodata, nodata=nodata if nodata is not None else -9999,
        )
        self._nodata = self._vrt.nodata

    def read(self, row0, col0, rows, cols) -> np.ndarray:
        data = self._vrt.read(1, window=Window(col0, row0, cols, rows), out_dtype="float32",
                              boundless=False)
        data[data == self._nodata] = np.nan
        return data

    def close(self):
        self._vrt.close()
        self._src.close()


def build_arrays(layers: dict, grid: Grid, tile_cells: int = 128, progress=None):
    """Run the tile loop; returns {variable: 2-D array (nrows, ncols)}."""
    dtypes = {n: np.uint8 for n in ALL_VARS}
    dtypes.update(fbfm40_mode=np.int16, canopy_height_mean_m=np.float32)
    result = {n: np.zeros((grid.nrows, grid.ncols), dtype=dtypes[n]) for n in ALL_VARS}
    result["fbfm40_mode"][:] = MODE_FILL
    result["canopy_cover_mean_pct"] = np.full((grid.nrows, grid.ncols), np.nan, dtype=np.float32)
    result["canopy_height_mean_m"][:] = np.nan
    tiles = [(r, c) for r in range(0, grid.nrows, tile_cells) for c in range(0, grid.ncols, tile_cells)]
    for i, (r, c) in enumerate(tiles):
        nr, nc = min(tile_cells, grid.nrows - r), min(tile_cells, grid.ncols - c)
        window = (r * BLOCK, c * BLOCK, nr * BLOCK, nc * BLOCK)
        cell = aggregate_tile(layers["nlcd"].read(*window), layers["fbfm"].read(*window),
                              layers["cover"].read(*window),
                              layers["height"].read(*window) * CANOPY_HEIGHT_SCALE)
        for name, values in cell.items():
            result[name][r:r + nr, c:c + nc] = values
        if progress:
            progress(i + 1, len(tiles))
    return result


# ------------------------------------------------------------------------------------ validation
def validate_arrays(arrays: dict, grid: Grid, bbox=BBOX):
    """Structure and sum gates (plan section 6 step 3, items 1-2).  Raises ValueError."""
    if grid.x0 % CELL_M or grid.y1 % CELL_M:
        raise ValueError("grid origin is not a multiple of the cell size")
    valid = arrays["valid_pct"]
    if not (valid > 0).any():
        raise ValueError("bundle has no valid cells")
    good = valid >= 50
    for label, groups in (("NLCD", NLCD_GROUPS), ("FBFM", FBFM_GROUPS)):
        total = sum(arrays[n].astype(np.int32) for n, _ in groups)
        if np.any(np.abs(total[good] - 100) > SUM_TOLERANCE):
            raise ValueError(f"{label} shares do not sum to 100 in some cells with valid_pct >= 50")
    if bbox is not None:
        xx, yy = np.meshgrid(grid.x_centres, grid.y_centres)
        lon, lat = pyproj.Transformer.from_crs(f"EPSG:{CRS_EPSG}", "EPSG:4326",
                                               always_xy=True).transform(xx, yy)
        west, east, south, north = bbox
        inside = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)
        has = valid > 0
        for axis, name in ((1, "row"), (0, "column")):
            populated = inside.any(axis=axis)
            empty = populated & ~(inside & has).any(axis=axis)
            if empty.any():
                raise ValueError(f"{int(empty.sum())} all-nodata {name}(s) inside the domain")


def validate_bundle(bundle_path: Path, manifest_path: Path | None = None) -> dict:
    """Re-check a built bundle against its manifest before it is registered. Raises ValueError."""
    bundle_path = Path(bundle_path)
    manifest_path = Path(manifest_path) if manifest_path else bundle_path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != GC_SCHEMA_VERSION:
        raise ValueError("unsupported ground cover bundle schema")
    if manifest.get("synthetic"):
        raise ValueError("synthetic ground cover bundles cannot be registered")
    if manifest.get("sha256") != sha256_file(bundle_path):
        raise ValueError("ground cover bundle checksum mismatch")
    gates = manifest.get("validation") or {}
    if not all(gates.get(k) is True for k in ("crs_validated", "units_validated", "nodata_validated")):
        raise ValueError("ground cover manifest is missing required validation gates")
    with xr.open_dataset(bundle_path) as ds:
        missing = set(ALL_VARS) - set(ds.data_vars)
        if missing:
            raise ValueError(f"ground cover variables missing: {sorted(missing)}")
        crs = pyproj.CRS.from_wkt(ds.attrs["crs_wkt"])
        if crs.to_epsg() != CRS_EPSG:
            raise ValueError(f"ground cover CRS must be EPSG:{CRS_EPSG}")
        x, y = ds["x"].values, ds["y"].values
        if ds.attrs.get("cell_size_m") != CELL_M or not (
                np.allclose(np.diff(x), CELL_M) and np.allclose(np.diff(y), -CELL_M)):
            raise ValueError(f"ground cover grid must be regular at {CELL_M} m")
        if (x[0] - CELL_M / 2) % CELL_M or (y[0] + CELL_M / 2) % CELL_M:
            raise ValueError("ground cover origin is not a multiple of the cell size")
        fingerprint = grid_fingerprint(x, y, ds.attrs["crs_wkt"])
        if fingerprint != manifest.get("grid_fingerprint") or ds.attrs.get("grid_fingerprint") != fingerprint:
            raise ValueError("ground cover grid fingerprint mismatch")
        arrays = {n: ds[n].values for n in ALL_VARS}
        validate_arrays(arrays, Grid(float(x[0] - CELL_M / 2), float(y[0] + CELL_M / 2), len(x), len(y)),
                        bbox=None)
        manifest["cells_valid_fraction"] = float((arrays["valid_pct"] >= 50).mean())
    return manifest


# ----------------------------------------------------------------------------------- build
LAYER_SPECS = {  # key -> (source product, expected manifest units, resampling)
    "nlcd": ("nlcd_class", "code", Resampling.nearest),
    "fbfm": ("fbfm40", "code", Resampling.nearest),
    "cover": ("canopy_cover", "percent", Resampling.average),
    "height": ("canopy_height", "m", Resampling.average),
}


def _check_sources(source_dir: Path, verify_checksums: bool):
    manifest = json.loads((source_dir / "source_manifest.json").read_text())
    products = manifest.get("products", {})
    resolved = {}
    for key, (product, units, _) in LAYER_SPECS.items():
        if product not in products:
            raise ValueError(f"source product {product!r} missing from source_manifest.json "
                             "(for NLCD see docs/spatial_fuel_moisture_runbook.md section 6)")
        entry = products[product]
        if entry.get("units") != units:
            raise ValueError(f"{product} units must be {units!r}, got {entry.get('units')!r}")
        # manifest paths can be stale after moving machines: fall back to the file name in source_dir
        path = Path(entry["path"])
        if not path.is_file():
            path = source_dir / path.name
        if not path.is_file():
            raise FileNotFoundError(f"{product} raster not found: {entry['path']}")
        if verify_checksums and sha256_file(path) != entry.get("sha256"):
            raise ValueError(f"{product} checksum differs from source_manifest.json")
        resolved[key] = path
    releases = {products[p].get("source_release") for p in ("fbfm40", "canopy_cover", "canopy_height")}
    if None in releases or len(releases) != 1:
        raise ValueError("FBFM40, canopy cover and canopy height must share one LANDFIRE release")
    return manifest, resolved


def write_bundle(arrays, grid, version, bundle_dir: Path, source_manifest, bbox=BBOX, synthetic=False):
    bundle = bundle_dir / f"ground_cover_static_{version}.nc"
    if bundle.exists():
        raise FileExistsError(f"immutable bundle already exists: {bundle}")
    crs_wkt = grid.crs.to_wkt()
    fingerprint = grid_fingerprint(grid.x_centres, grid.y_centres, crs_wkt)
    data_vars = {n: (("y", "x"), arrays[n]) for n in ALL_VARS}
    ds = xr.Dataset(data_vars, coords={"x": grid.x_centres, "y": grid.y_centres}, attrs={
        "schema_version": GC_SCHEMA_VERSION, "bundle_version": version, "cell_size_m": CELL_M,
        "grid_fingerprint": fingerprint, "crs_wkt": crs_wkt,
        "bbox": list(bbox) if bbox else [], "synthetic": int(synthetic)})
    for name in ALL_VARS:
        ds[name].attrs["units"] = ("code" if name == "fbfm40_mode" else "m" if name.endswith("_m")
                                   else "percent")
    labels = {n: label for n, label in NLCD_GROUPS + FBFM_GROUPS}
    for name, label in labels.items():
        ds[name].attrs["label"] = label
    enc = {n: {"zlib": True, "shuffle": True, "complevel": 4} for n in ALL_VARS}
    enc["fbfm40_mode"]["_FillValue"] = MODE_FILL
    for n in ("canopy_cover_mean_pct", "canopy_height_mean_m"):
        enc[n]["_FillValue"] = np.float32(np.nan)
    ds.to_netcdf(bundle, engine="netcdf4", encoding=enc)
    size = bundle.stat().st_size
    if size > MAX_BUNDLE_BYTES:
        bundle.unlink()
        raise ValueError(f"bundle is {size / 1e6:.0f} MB (> 100 MB); reconsider the cell size")
    manifest = {
        "schema_version": GC_SCHEMA_VERSION, "bundle_version": version, "sha256": sha256_file(bundle),
        "grid_fingerprint": fingerprint, "crs_wkt": crs_wkt, "cell_size_m": CELL_M,
        "bbox": list(bbox) if bbox else [], "shape": [grid.nrows, grid.ncols],
        "origin": {"x0": grid.x0, "y1": grid.y1},
        "variables": ALL_VARS,
        "nlcd_groups": dict(NLCD_GROUPS), "fbfm_groups": dict(FBFM_GROUPS),
        "conventions": "shares are percent of each layer's valid 30 m pixels; valid_pct is the "
                       "percent valid in all four inputs; nodata is never counted as other",
        "canopy_height_source_scale_to_m": CANOPY_HEIGHT_SCALE,
        "source_manifest": source_manifest, "synthetic": synthetic,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "validation": {"crs_validated": True, "units_validated": True, "nodata_validated": True},
    }
    manifest_path = bundle.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return bundle, manifest_path


def build(version: str, source_dir: Path | None = None, bundle_dir: Path | None = None,
          bbox=BBOX, grid: Grid | None = None, tile_cells: int = 128,
          verify_checksums: bool = True, source_override: dict | None = None, quiet=False):
    source_dir = source_dir or paths.STATIC_SOURCE_DIR
    bundle_dir = bundle_dir or paths.STATIC_BUNDLE_DIR
    if source_override:  # tests: bypass the source manifest
        resolved, source_manifest = dict(source_override), {"products": {}}
    else:
        source_manifest, resolved = _check_sources(source_dir, verify_checksums)
    grid = grid or grid_for_bbox(bbox)
    layers = {k: Layer(resolved[k], grid, LAYER_SPECS[k][2]) for k in LAYER_SPECS}
    try:
        def progress(i, n):
            if not quiet and (i == n or i % 10 == 0):
                print(f"tile {i}/{n}", flush=True)
        arrays = build_arrays(layers, grid, tile_cells, progress)
    finally:
        for layer in layers.values():
            layer.close()
    validate_arrays(arrays, grid, bbox)  # refuse to write anything if the structure/sum gates fail
    bundle_dir.mkdir(parents=True, exist_ok=True)
    bundle, manifest_path = write_bundle(arrays, grid, version, bundle_dir, source_manifest, bbox)
    if not quiet:
        print(bundle)
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build immutable ground_cover_static NetCDF bundle")
    parser.add_argument("--version", required=True)
    parser.add_argument("--tile-cells", type=int, default=128, help="output cells per tile side")
    parser.add_argument("--skip-checksums", action="store_true")
    args = parser.parse_args()
    build(args.version, tile_cells=args.tile_cells, verify_checksums=not args.skip_checksums)
