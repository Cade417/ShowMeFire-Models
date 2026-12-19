import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import Affine

from static_features import build_ground_cover_bundle as gc

B = gc.BLOCK


def _tile(value, cells=(1, 1)):
    return np.full((cells[0] * B, cells[1] * B), value, dtype="float32")


def _agg(nlcd, fbfm, cover=None, height=None):
    cover = _tile(50, (nlcd.shape[0] // B, nlcd.shape[1] // B)) if cover is None else cover
    height = _tile(10, (nlcd.shape[0] // B, nlcd.shape[1] // B)) if height is None else height
    return gc.aggregate_tile(nlcd, fbfm, cover, height)


class PercentSharesTests(unittest.TestCase):
    def test_sums_to_exactly_100_with_largest_remainder(self):
        counts = np.array([1, 1, 1]).reshape(3, 1, 1)  # 33.33 each -> one cell gets the extra point
        shares = gc.percent_shares(counts)[:, 0, 0]
        self.assertEqual(int(shares.sum()), 100)
        self.assertEqual(sorted(shares.tolist()), [33, 33, 34])

    def test_empty_cell_stays_zero(self):
        shares = gc.percent_shares(np.zeros((4, 2, 2), dtype=int))
        self.assertEqual(int(shares.sum()), 0)

    def test_random_counts_always_sum_to_100(self):
        rng = np.random.default_rng(0)
        counts = rng.integers(0, 40, size=(10, 30, 30))
        counts[:, 0, 0] = 0
        shares = gc.percent_shares(counts).sum(axis=0)
        has = counts.sum(axis=0) > 0
        self.assertTrue(np.all(shares[has] == 100))
        self.assertTrue(np.all(shares[~has] == 0))


class AggregateTileTests(unittest.TestCase):
    def test_exact_blocks(self):
        # one 16x16 cell: left half forest (42), right quarter water (11), rest crops (82)
        nlcd = _tile(82)
        nlcd[:, :8] = 42
        nlcd[:, 8:12] = 11
        fbfm = _tile(183)  # timber litter
        fbfm[:, :4] = 102  # grass
        out = _agg(nlcd, fbfm)
        self.assertEqual(int(out["nlcd_forest_pct"][0, 0]), 50)
        self.assertEqual(int(out["nlcd_water_pct"][0, 0]), 25)
        self.assertEqual(int(out["nlcd_crops_pct"][0, 0]), 25)
        self.assertEqual(int(out["fbfm_grass_pct"][0, 0]), 25)
        self.assertEqual(int(out["fbfm_timber_litter_pct"][0, 0]), 75)
        self.assertEqual(int(out["fbfm40_mode"][0, 0]), 183)
        self.assertEqual(int(out["valid_pct"][0, 0]), 100)
        self.assertAlmostEqual(float(out["canopy_cover_mean_pct"][0, 0]), 50.0)
        self.assertAlmostEqual(float(out["canopy_height_mean_m"][0, 0]), 10.0)

    def test_cells_are_independent_and_shapes_are_cells(self):
        nlcd = np.concatenate([_tile(41), _tile(71)], axis=1)  # two cells side by side
        fbfm = np.concatenate([_tile(91), _tile(145)], axis=1)
        out = _agg(nlcd, fbfm)
        self.assertEqual(out["nlcd_forest_pct"].shape, (1, 2))
        self.assertEqual(out["nlcd_forest_pct"].tolist(), [[100, 0]])
        self.assertEqual(out["nlcd_grass_pct"].tolist(), [[0, 100]])
        self.assertEqual(out["fbfm_nb_developed_pct"].tolist(), [[100, 0]])
        self.assertEqual(out["fbfm_shrub_pct"].tolist(), [[0, 100]])
        self.assertEqual(out["fbfm40_mode"].tolist(), [[91, 145]])

    def test_class_groupings(self):
        for code, name in [(21, "nlcd_developed_pct"), (24, "nlcd_developed_pct"),
                           (43, "nlcd_forest_pct"), (52, "nlcd_shrub_pct"), (81, "nlcd_pasture_pct"),
                           (90, "nlcd_wetlands_pct"), (95, "nlcd_wetlands_pct"),
                           (12, "nlcd_other_pct"), (51, "nlcd_other_pct"), (74, "nlcd_other_pct")]:
            out = _agg(_tile(code), _tile(101))
            self.assertEqual(int(out[name][0, 0]), 100, code)
        for code, name in [(92, "fbfm_nb_snow_pct"), (93, "fbfm_nb_cropland_pct"),
                           (98, "fbfm_nb_water_pct"), (99, "fbfm_nb_bare_pct"),
                           (122, "fbfm_grass_shrub_pct"), (163, "fbfm_timber_understory_pct"),
                           (202, "fbfm_slash_pct"), (7, "fbfm_other_pct")]:
            out = _agg(_tile(41), _tile(code))
            self.assertEqual(int(out[name][0, 0]), 100, code)

    def test_nodata_is_excluded_not_counted_as_other(self):
        nlcd = _tile(41)
        nlcd[:, :8] = np.nan  # half the cell nodata
        fbfm = _tile(np.nan)  # whole layer nodata
        out = _agg(nlcd, fbfm)
        self.assertEqual(int(out["nlcd_forest_pct"][0, 0]), 100)  # share of the valid pixels
        self.assertEqual(int(out["nlcd_other_pct"][0, 0]), 0)
        self.assertEqual(sum(int(out[n][0, 0]) for n, _ in gc.FBFM_GROUPS), 0)
        self.assertEqual(int(out["fbfm40_mode"][0, 0]), gc.MODE_FILL)
        self.assertEqual(int(out["valid_pct"][0, 0]), 0)  # fbfm missing everywhere

    def test_valid_pct_is_intersection_of_all_inputs(self):
        nlcd, fbfm = _tile(41), _tile(183)
        cover = _tile(30)
        cover[:4, :] = np.nan  # a quarter of pixels lack canopy cover
        out = _agg(nlcd, fbfm, cover=cover)
        self.assertEqual(int(out["valid_pct"][0, 0]), 75)
        self.assertAlmostEqual(float(out["canopy_cover_mean_pct"][0, 0]), 30.0)  # mean over valid only

    def test_mode_ties_resolve_to_lowest_code(self):
        fbfm = _tile(145)
        fbfm[:, :8] = 102
        out = _agg(_tile(41), fbfm)
        self.assertEqual(int(out["fbfm40_mode"][0, 0]), 102)

    def test_rejects_tile_not_multiple_of_block(self):
        with self.assertRaises(ValueError):
            _agg(np.full((20, 16), 41, dtype="float32"), np.full((20, 16), 101, dtype="float32"),
                 np.full((20, 16), 5, dtype="float32"), np.full((20, 16), 5, dtype="float32"))


class ValidateArraysTests(unittest.TestCase):
    def _arrays(self):
        out = _agg(_tile(41, (2, 2)), _tile(183, (2, 2)))
        return out, gc.Grid(x0=480.0 * 100, y1=480.0 * 100, ncols=2, nrows=2)

    def test_passes_on_good_data(self):
        arrays, grid = self._arrays()
        gc.validate_arrays(arrays, grid, bbox=None)

    def test_fails_when_shares_do_not_sum(self):
        arrays, grid = self._arrays()
        arrays["nlcd_forest_pct"][0, 0] = 60
        with self.assertRaisesRegex(ValueError, "NLCD shares"):
            gc.validate_arrays(arrays, grid, bbox=None)

    def test_fails_when_origin_not_snapped(self):
        arrays, _ = self._arrays()
        with self.assertRaisesRegex(ValueError, "origin"):
            gc.validate_arrays(arrays, gc.Grid(x0=100.0, y1=480.0, ncols=2, nrows=2), bbox=None)

    def test_fails_with_no_valid_cells(self):
        arrays, grid = self._arrays()
        arrays["valid_pct"][:] = 0
        with self.assertRaisesRegex(ValueError, "no valid cells"):
            gc.validate_arrays(arrays, grid, bbox=None)


class GridTests(unittest.TestCase):
    def test_default_grid_is_snapped_and_reasonably_sized(self):
        grid = gc.grid_for_bbox()
        self.assertEqual(grid.x0 % 480, 0)
        self.assertEqual(grid.y1 % 480, 0)
        self.assertTrue(1000 < grid.ncols < 2500 and 1000 < grid.nrows < 2500, (grid.ncols, grid.nrows))


class EndToEndTests(unittest.TestCase):
    """Tiny GeoTIFFs in EPSG:5070 through WarpedVRT, the tile loop, validation and the writer."""

    def _write(self, path, array, nodata):
        grid = gc.Grid(x0=480.0 * 100, y1=480.0 * 100, ncols=3, nrows=2)
        with rasterio.open(path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
                           count=1, dtype="int16", crs="EPSG:5070",
                           transform=grid.master_transform, nodata=nodata) as dst:
            dst.write(array.astype("int16"), 1)
        return grid

    def test_build_writes_valid_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shape = (2 * B, 3 * B)
            nlcd = np.full(shape, 41)
            nlcd[:, B:2 * B] = 82  # middle cell crops
            fbfm = np.full(shape, 183)
            fbfm[:, B:2 * B] = 93
            cover = np.full(shape, 40)
            height = np.full(shape, 120)  # LANDFIRE stores metres x 10
            fbfm[:4, :4] = -9999  # a bit of nodata in the first cell
            for name, arr in (("nlcd", nlcd), ("fbfm", fbfm), ("cover", cover), ("height", height)):
                grid = self._write(tmp / f"{name}.tif", arr, -9999)
            out_dir = tmp / "bundles"
            bundle = gc.build(
                "9.9.9", bundle_dir=out_dir, bbox=None, grid=grid, tile_cells=2, quiet=True,
                source_override={"nlcd": tmp / "nlcd.tif", "fbfm": tmp / "fbfm.tif",
                                 "cover": tmp / "cover.tif", "height": tmp / "height.tif"})
            manifest = json.loads(bundle.with_suffix(".json").read_text())
            self.assertEqual(manifest["cell_size_m"], 480)
            self.assertEqual(manifest["shape"], [2, 3])
            self.assertTrue(all(manifest["validation"].values()))
            self.assertFalse(manifest["synthetic"])
            with xr.open_dataset(bundle) as ds:
                self.assertEqual(ds["nlcd_forest_pct"].values.tolist(), [[100, 0, 100]] * 2)
                self.assertEqual(ds["nlcd_crops_pct"].values.tolist(), [[0, 100, 0]] * 2)
                self.assertEqual(ds["fbfm_nb_cropland_pct"].values[0, 1], 100)
                self.assertEqual(int(ds["valid_pct"].values[0, 0]), 94)  # 16 of 256 pixels lack fuel
                self.assertEqual(int(ds["fbfm40_mode"].values[1, 2]), 183)
                self.assertAlmostEqual(float(ds["canopy_cover_mean_pct"].values[1, 1]), 40.0)
                self.assertAlmostEqual(float(ds["canopy_height_mean_m"].values[1, 1]), 12.0, places=4)
            checked = gc.validate_bundle(bundle)  # what register_ground_cover_static runs
            self.assertEqual(checked["bundle_version"], "9.9.9")
            self.assertEqual(checked["cells_valid_fraction"], 1.0)
            tampered = bundle.with_suffix(".json")
            tampered.write_text(tampered.read_text().replace(manifest["sha256"], "0" * 64))
            with self.assertRaisesRegex(ValueError, "checksum"):
                gc.validate_bundle(bundle)
            tampered.write_text(json.dumps({**manifest}))  # restore
            with self.assertRaises(FileExistsError):  # bundles are immutable
                gc.build("9.9.9", bundle_dir=out_dir, bbox=None, grid=grid, quiet=True,
                         source_override={"nlcd": tmp / "nlcd.tif", "fbfm": tmp / "fbfm.tif",
                                          "cover": tmp / "cover.tif", "height": tmp / "height.tif"})


if __name__ == "__main__":
    unittest.main()
