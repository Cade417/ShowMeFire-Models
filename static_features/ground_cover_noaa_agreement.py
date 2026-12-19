"""Validation gate: compare ground_cover_static NLCD shares with NOAA NGFS ``LAND_COVER`` strings.

Plan: api/docs/ground_cover_product_plan.md section 6 step 3, item 4.

For every incident that has a NOAA ``LAND_COVER`` string, average our NLCD shares (area-weighted)
over the incident's detection-footprint polygons, then fit non-negative least squares from our ten
NLCD groups to each NOAA class.  The fitted weights define the mapping the API will use; the
errors say how well that mapping agrees.  Errors are in-sample (one fit over all incidents), so
treat them as an optimistic bound.

    python static_features/ground_cover_noaa_agreement.py --bundle <nc> --out <dir> \
        [--incidents incidents.geojson --footprints footprints.geojson]

With no --incidents/--footprints files the live public API is fetched (read-only GETs).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyproj
import xarray as xr
from scipy.optimize import nnls
from shapely.geometry import Polygon, box
from shapely.ops import transform as shp_transform

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from static_features.build_ground_cover_bundle import CELL_M, NLCD_GROUPS  # noqa: E402

API = "https://api.showmefire.org"
NOAA_CLASSES = ["Trees", "Grass/Herbs", "Shrubs", "Cropland", "Developed", "Water", "Barren"]
NLCD_VARS = [name for name, _ in NLCD_GROUPS]
MAJOR = ("Trees", "Grass/Herbs", "Cropland", "Developed")  # Shrubs/Water/Barren are rare in Missouri


def parse_land_cover(text):
    out = {}
    for part in (text or "").split(","):
        if ":" in part:
            name, value = part.rsplit(":", 1)
            try:
                out[name.strip()] = float(value)
            except ValueError:
                pass
    return out


def fetch_json(url):
    with urllib.request.urlopen(url, timeout=90) as response:
        return json.load(response)


class Bundle:
    def __init__(self, path):
        self.ds = xr.open_dataset(path)
        self.x = self.ds["x"].values
        self.y = self.ds["y"].values
        self.x0 = float(self.x[0]) - CELL_M / 2
        self.y1 = float(self.y[0]) + CELL_M / 2
        self.shares = np.stack([self.ds[v].values.astype("float64") for v in NLCD_VARS])
        self.valid = self.ds["valid_pct"].values
        self.to_proj = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform

    def polygon_shares(self, lonlat_rings):
        """Area-weighted mean NLCD shares (10,) over a polygon/multipolygon in lon/lat; None if no data."""
        total = np.zeros(len(NLCD_VARS))
        weight = 0.0
        for ring in lonlat_rings:
            poly = shp_transform(self.to_proj, Polygon(ring))
            if not poly.is_valid or poly.is_empty:
                poly = poly.buffer(0)
            minx, miny, maxx, maxy = poly.bounds
            c0, c1 = int((minx - self.x0) // CELL_M), int((maxx - self.x0) // CELL_M)
            r0, r1 = int((self.y1 - maxy) // CELL_M), int((self.y1 - miny) // CELL_M)
            for r in range(max(r0, 0), min(r1, len(self.y) - 1) + 1):
                for c in range(max(c0, 0), min(c1, len(self.x) - 1) + 1):
                    if self.valid[r, c] <= 0:
                        continue
                    cell = box(self.x0 + c * CELL_M, self.y1 - (r + 1) * CELL_M,
                               self.x0 + (c + 1) * CELL_M, self.y1 - r * CELL_M)
                    area = poly.intersection(cell).area
                    if area > 0:
                        total += area * self.shares[:, r, c]
                        weight += area
        return total / weight if weight > 0 else None


def collect(bundle, incidents, footprints):
    by_incident = defaultdict(list)
    for feature in footprints["features"]:
        geom = feature.get("geometry") or {}
        incident_id = (feature.get("properties") or {}).get("INCIDENT_ID")
        if geom.get("type") == "Polygon":
            by_incident[incident_id].append(geom["coordinates"][0])
        elif geom.get("type") == "MultiPolygon":
            by_incident[incident_id].extend(p[0] for p in geom["coordinates"])
    rows = []
    for feature in incidents["features"]:
        props = feature.get("properties") or {}
        noaa = parse_land_cover(props.get("LAND_COVER"))
        rings = by_incident.get(props.get("INCIDENT_ID"))
        if not noaa or not rings:
            continue
        ours = bundle.polygon_shares(rings)
        if ours is None:
            continue
        rows.append({"incident_id": props["INCIDENT_ID"], "satellite": props.get("SATELLITE"),
                     "n_footprints": len(rings), "ours": ours,
                     "noaa": np.array([noaa.get(k, 0.0) for k in NOAA_CLASSES])})
    return rows


def analyse(rows):
    X = np.array([r["ours"] for r in rows])  # percent shares, (n, 10)
    Y = np.array([r["noaa"] for r in rows])  # percent, (n, 7)
    weights = {}
    pred = np.zeros_like(Y)
    for j, name in enumerate(NOAA_CLASSES):
        w, _ = nnls(X, Y[:, j])
        weights[name] = {v: round(float(x), 3) for v, x in zip(NLCD_VARS, w) if x > 1e-6}
        pred[:, j] = X @ w
    err = np.abs(pred - Y)
    stats = {}
    for j, name in enumerate(NOAA_CLASSES):
        stats[name] = {"mean_abs_error": round(float(err[:, j].mean()), 2),
                       "median_abs_error": round(float(np.median(err[:, j])), 2),
                       "noaa_mean": round(float(Y[:, j].mean()), 2),
                       "correlation": round(float(np.corrcoef(pred[:, j], Y[:, j])[0, 1]), 3)
                       if Y[:, j].std() > 0 and pred[:, j].std() > 0 else None}
    single = np.array([r["n_footprints"] == 1 for r in rows])
    stats_single = {name: round(float(np.median(err[single, j])), 2) if single.any() else None
                    for j, name in enumerate(NOAA_CLASSES)}
    return {"n_incidents": len(rows), "n_single_footprint": int(single.sum()),
            "nnls_weights": weights, "per_class": stats,
            "median_abs_error_single_footprint_incidents": stats_single,
            "target_met": all(stats[c]["median_abs_error"] <= 15 for c in MAJOR),
            "note": "errors are in-sample; target is median abs error <= ~10-15 points per major class"}, X, Y, pred


def scatter(path, Y, pred):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, j, name in zip(axes.flat, range(len(NOAA_CLASSES)), NOAA_CLASSES):
        ax.scatter(Y[:, j], pred[:, j], s=10, alpha=0.5)
        ax.plot([0, 100], [0, 100], "k--", lw=0.8)
        ax.set(title=name, xlabel="NOAA %", ylabel="ours (NNLS-mapped) %", xlim=(0, 100), ylim=(0, 100))
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--incidents", type=Path)
    parser.add_argument("--footprints", type=Path)
    args = parser.parse_args()
    incidents = json.loads(args.incidents.read_text()) if args.incidents else fetch_json(
        f"{API}/api/fires/incidents.geojson?limit=500")
    footprints = json.loads(args.footprints.read_text()) if args.footprints else fetch_json(
        f"{API}/fires/detections-footprints.geojson?limit=500")
    rows = collect(Bundle(args.bundle), incidents, footprints)
    if len(rows) < 10:
        raise SystemExit(f"only {len(rows)} comparable incidents; need at least 10")
    report, _, Y, pred = analyse(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "noaa_agreement.json").write_text(json.dumps(report, indent=2))
    scatter(args.out / "noaa_agreement_scatter.png", Y, pred)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
