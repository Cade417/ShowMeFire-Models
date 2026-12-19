import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyproj
import xarray as xr

from static_features import build_ground_cover_bundle as gc
from static_features import ground_cover_noaa_agreement as agree


def _bundle(tmp: Path):
    """2 x 2 cells around (-92.3, 38.6): left column forest, right column crops."""
    x, y = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform(-92.3, 38.6)
    grid = gc.Grid(np.floor(x / 480) * 480 - 480, np.ceil(y / 480) * 480 + 480, 2, 2)
    data = {n: (("y", "x"), np.zeros((2, 2), dtype="uint8")) for n in agree.NLCD_VARS}
    data["nlcd_forest_pct"] = (("y", "x"), np.array([[100, 0], [100, 0]], dtype="uint8"))
    data["nlcd_crops_pct"] = (("y", "x"), np.array([[0, 100], [0, 100]], dtype="uint8"))
    data["valid_pct"] = (("y", "x"), np.full((2, 2), 100, dtype="uint8"))
    path = tmp / "b.nc"
    xr.Dataset(data, coords={"x": grid.x_centres, "y": grid.y_centres}).to_netcdf(path)
    return path, grid


def _lonlat_box(grid, col0, col1, row0, row1):
    inv = pyproj.Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True).transform
    xs = [grid.x0 + col0 * 480 + 10, grid.x0 + col1 * 480 - 10]
    ys = [grid.y1 - row1 * 480 + 10, grid.y1 - row0 * 480 - 10]
    ring = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1]), (xs[0], ys[0])]
    return [inv(px, py) for px, py in ring]


class AgreementTests(unittest.TestCase):
    def test_parse_land_cover(self):
        self.assertEqual(agree.parse_land_cover("Trees:91,Grass/Herbs:4,Cropland:1"),
                         {"Trees": 91.0, "Grass/Herbs": 4.0, "Cropland": 1.0})
        self.assertEqual(agree.parse_land_cover(None), {})
        self.assertEqual(agree.parse_land_cover("garbage,Trees:x"), {})

    def test_polygon_shares_area_weighted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, grid = _bundle(Path(tmp))
            bundle = agree.Bundle(path)
            forest = bundle.polygon_shares([_lonlat_box(grid, 0, 1, 0, 2)])
            crops = bundle.polygon_shares([_lonlat_box(grid, 1, 2, 0, 2)])
            both = bundle.polygon_shares([_lonlat_box(grid, 0, 2, 0, 2)])
            i_f, i_c = agree.NLCD_VARS.index("nlcd_forest_pct"), agree.NLCD_VARS.index("nlcd_crops_pct")
            self.assertAlmostEqual(forest[i_f], 100.0, places=3)
            self.assertAlmostEqual(crops[i_c], 100.0, places=3)
            self.assertAlmostEqual(both[i_f], 50.0, delta=1.5)
            bundle.ds.close()

    def test_outside_bundle_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = _bundle(Path(tmp))
            bundle = agree.Bundle(path)
            far = [(-90.0, 36.0), (-89.99, 36.0), (-89.99, 36.01), (-90.0, 36.01), (-90.0, 36.0)]
            self.assertIsNone(bundle.polygon_shares([far]))
            bundle.ds.close()

    def test_analyse_recovers_known_mapping(self):
        rng = np.random.default_rng(1)
        rows = []
        for i in range(60):
            forest, crops = rng.uniform(0, 100, 2)
            total = forest + crops
            ours = np.zeros(len(agree.NLCD_VARS))
            ours[agree.NLCD_VARS.index("nlcd_forest_pct")] = 100 * forest / total
            ours[agree.NLCD_VARS.index("nlcd_crops_pct")] = 100 * crops / total
            noaa = np.zeros(len(agree.NOAA_CLASSES))
            noaa[agree.NOAA_CLASSES.index("Trees")] = ours[agree.NLCD_VARS.index("nlcd_forest_pct")]
            noaa[agree.NOAA_CLASSES.index("Cropland")] = ours[agree.NLCD_VARS.index("nlcd_crops_pct")]
            rows.append({"incident_id": i, "satellite": "GOES-19", "n_footprints": 1 + i % 2,
                         "ours": ours, "noaa": noaa})
        report, _, _, _ = agree.analyse(rows)
        self.assertEqual(report["nnls_weights"]["Trees"], {"nlcd_forest_pct": 1.0})
        self.assertEqual(report["nnls_weights"]["Cropland"], {"nlcd_crops_pct": 1.0})
        self.assertLess(report["per_class"]["Trees"]["median_abs_error"], 0.01)
        self.assertTrue(report["target_met"])


if __name__ == "__main__":
    unittest.main()
