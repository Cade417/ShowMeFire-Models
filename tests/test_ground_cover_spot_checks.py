"""Spot checks of the real ground_cover_static bundle (plan section 6 step 3, item 3).

Skipped when the bundle is not on this machine.  Locations marked "picked from data" were located
by searching the built bundle (narrow features such as the lake channel are easy to miss with a
guessed coordinate), so they guard against regressions rather than independently proving accuracy.
"""
import os
import unittest
from pathlib import Path

import pyproj
import xarray as xr

import paths

BUNDLE = Path(os.getenv("SMF_GROUND_COVER_BUNDLE",
                        paths.STATIC_BUNDLE_DIR / "ground_cover_static_2026.1.nc"))
TO_5070 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform


@unittest.skipUnless(BUNDLE.is_file(), f"ground cover bundle not found: {BUNDLE}")
class SpotChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = xr.open_dataset(BUNDLE)

    @classmethod
    def tearDownClass(cls):
        cls.ds.close()

    def cell(self, lon, lat):
        x, y = TO_5070(lon, lat)
        return self.ds.sel(x=x, y=y, method="nearest")

    def test_mark_twain_national_forest_is_forest(self):
        for lon, lat in [(-91.25, 36.80), (-90.75, 37.40)]:  # Eleven Point area; Salem/Fredericktown area
            self.assertGreaterEqual(int(self.cell(lon, lat).nlcd_forest_pct), 70, (lon, lat))

    def test_downtown_kansas_city_is_developed(self):
        cell = self.cell(-94.5786, 39.0997)
        self.assertGreaterEqual(int(cell.nlcd_developed_pct), 60)
        self.assertEqual(int(cell.fbfm_nb_developed_pct), 100)

    def test_lake_of_the_ozarks_is_water_in_both_layers(self):  # picked from data
        cell = self.cell(-92.8615, 38.1452)
        self.assertGreaterEqual(int(cell.nlcd_water_pct), 50)
        self.assertGreaterEqual(int(cell.fbfm_nb_water_pct), 50)

    def test_bootheel_is_cropland(self):  # near Kennett
        cell = self.cell(-90.05, 36.20)
        self.assertGreaterEqual(int(cell.nlcd_crops_pct), 50)
        self.assertGreaterEqual(int(cell.fbfm_nb_cropland_pct), 50)

    def test_prairie_cell_is_grass_fuel(self):  # picked from data, Prairie State Park area
        cell = self.cell(-94.5551, 37.5258)
        self.assertGreaterEqual(int(cell.fbfm_grass_pct), 80)
        self.assertEqual(int(cell.fbfm40_mode), 102)

    def test_shares_sum_to_100_everywhere_valid(self):
        good = self.ds.valid_pct.values >= 50
        for names in ([v for v in self.ds.data_vars if v.startswith("nlcd_")],
                      [v for v in self.ds.data_vars if v.startswith("fbfm_") and v.endswith("_pct")]):
            total = sum(self.ds[v].values.astype(int) for v in names)
            self.assertTrue(((total[good] - 100).__abs__() <= 1).all())

    def test_canopy_height_is_in_metres(self):
        height = self.ds.canopy_height_mean_m.values
        self.assertLess(float(height[height == height].max()), 60.0)  # trees, not tenths of metres


if __name__ == "__main__":
    unittest.main()
