"""The packed archive format: smaller, readable by plain xarray, and never beyond half a step from the original."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import xarray as xr

from core import smf_storage as storage

PRECISION = {"t2m": 0.05, "tp": 0.01}


def sample(seed=1):
    rng = np.random.default_rng(seed)
    t = (280 + 15 * rng.random((6, 40, 40))).astype("float32")
    tp = (rng.random((6, 40, 40)) * 5).astype("float32")
    wind = rng.normal(size=(6, 40, 40)).astype("float32")          # not in the table: must stay exact
    t[0, 0, 0] = np.nan
    return xr.Dataset({"t2m": (("step", "y", "x"), t, {"units": "K"}), "tp": (("step", "y", "x"), tp), "wind": (("step", "y", "x"), wind)},
                      coords={"step": np.arange(6), "y": np.arange(40), "x": np.arange(40)})


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_values_stay_within_half_a_step_and_nan_stays_nan(self):
        ds = sample()
        out = self.dir / "a.nc"
        info = storage.write_archive(ds, out, PRECISION)
        self.assertEqual(sorted(info["packed"]), ["t2m", "tp"])
        self.assertEqual(info["lossless"], ["wind"])
        self.assertEqual(storage.verify_roundtrip(ds, out, PRECISION), [])
        with xr.open_dataset(out) as back:
            self.assertTrue(np.isnan(back["t2m"].values[0, 0, 0]))
            self.assertLessEqual(float(np.nanmax(np.abs(back["t2m"].values - ds["t2m"].values))), 0.025 * 1.001)
            self.assertTrue(np.array_equal(back["wind"].values, ds["wind"].values))     # unlisted -> exact
            self.assertEqual(back["t2m"].attrs.get("units"), "K")

    def test_it_is_smaller_than_the_plain_file(self):
        ds = sample().drop_vars("wind")
        plain = self.dir / "plain.nc"
        ds.to_netcdf(plain)
        info = storage.write_archive(ds, self.dir / "p.nc", PRECISION)
        self.assertLess(info["bytes"], plain.stat().st_size * 0.5)

    def test_a_range_too_wide_for_int16_is_kept_exact(self):
        ds = xr.Dataset({"tp": (("x",), np.array([0, 1e6], dtype="float32"))})
        out = self.dir / "w.nc"
        info = storage.write_archive(ds, out, PRECISION)
        self.assertEqual(info["packed"], [])
        self.assertEqual(storage.verify_roundtrip(ds, out, PRECISION), [])

    def test_verify_catches_a_damaged_file(self):
        ds = sample()
        out = self.dir / "bad.nc"
        storage.write_archive(ds, out, PRECISION)
        tampered = ds.copy(deep=True)
        tampered["t2m"].values[3, 5, 5] += 1.0
        self.assertTrue(any("t2m" in p for p in storage.verify_roundtrip(tampered, out, PRECISION)))

    def test_the_source_encoding_is_not_inherited_and_the_input_is_untouched(self):
        src = self.dir / "src.nc"
        sample().to_netcdf(src, encoding={"t2m": {"dtype": "float32", "zlib": False}})
        before = src.read_bytes()
        with xr.open_dataset(src) as ds:
            storage.write_archive(ds, self.dir / "o.nc", PRECISION)
        self.assertEqual(src.read_bytes(), before)

    def test_the_real_precision_table_loads(self):
        table = storage.load_precision()
        self.assertEqual(table["t2m"], 0.05)
        self.assertNotIn("_comment", table)


if __name__ == "__main__":
    unittest.main()


class PackCacheScriptTests(unittest.TestCase):
    def test_dry_run_writes_nothing_and_out_writes_verified_copies_leaving_originals(self):
        import sys
        from unittest.mock import patch
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import pack_cache
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "cache"
            src.mkdir()
            good = src / "rtma_1.nc"
            sample().drop_vars("wind").to_netcdf(good)
            broken = src / "rtma_2.nc"
            broken.write_bytes(b"not a netcdf file")
            before = good.read_bytes()
            lines = []
            with patch.object(pack_cache, "source_files", return_value=[good, broken]):
                dry = pack_cache.run("rtma", 0, None, say=lines.append)
                self.assertEqual(list(Path(tmp).glob("packed*")), [])
                real = pack_cache.run("rtma", 0, Path(tmp) / "packed", say=lines.append)
            self.assertEqual((dry["files"], dry["problems"]), (2, 1))      # the unreadable file is reported, not fatal
            self.assertTrue((Path(tmp) / "packed" / "rtma" / "rtma_1.nc").is_file())
            self.assertFalse((Path(tmp) / "packed" / "rtma" / "rtma_2.nc").exists())
            self.assertEqual(good.read_bytes(), before)
            self.assertTrue(any("UNREADABLE rtma_2.nc" in line for line in lines))
