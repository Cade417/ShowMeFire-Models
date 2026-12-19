"""Regression: restored nightly bundles add a 09z f05-18 (and a reference) HRRR file for some days. Snapshots are one per
date, so creating one per FILE crashed with `UNIQUE constraint failed: snapshots.snapshot_date`, and the extractor's
`glob(...)[0]` would have picked the 09z file."""
import contextlib
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import paths
from core import hrrr_files
from scripts import create_snapshots


def make_cache(folder: Path):
    for name in ("hrrr_20261112_12z_f04-15.nc",
                 "hrrr_20261113_09z_f05-18.nc", "hrrr_20261113_12z_f04-15.nc",       # a day with both kinds
                 "hrrr_20261114_09z_f05-18.nc", "hrrr_20261114_12z_f04-15.nc",
                 "hrrr_20261118_12z_reference.nc", "hrrr_20261118_12z_f04-15.nc",    # reference grid beside the day file
                 "hrrr_20261120_09z_f05-18.nc",                                      # a day with ONLY the other kind
                 "backfill_manifest.json"):
        (folder / name).write_bytes(b"x")


class HrrrFileChoiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = Path(self.tmp.name)
        make_cache(self.cache)
        self.addCleanup(self.tmp.cleanup)

    def test_only_the_training_convention_is_chosen(self):
        chosen, ignored = hrrr_files.training_files(self.cache)
        self.assertEqual(sorted(chosen), ["2026-11-12", "2026-11-13", "2026-11-14", "2026-11-18"])
        self.assertTrue(all(path.name.endswith("_12z_f04-15.nc") for path in chosen.values()))
        self.assertEqual(sorted(ignored), ["hrrr_20261113_09z_f05-18.nc", "hrrr_20261114_09z_f05-18.nc",
                                           "hrrr_20261118_12z_reference.nc", "hrrr_20261120_09z_f05-18.nc"])

    def test_extractor_lookup_never_returns_the_other_kind(self):
        self.assertEqual(hrrr_files.training_file_for(self.cache, "20261113").name, "hrrr_20261113_12z_f04-15.nc")
        self.assertEqual(hrrr_files.training_file_for(self.cache, "2026-11-13").name, "hrrr_20261113_12z_f04-15.nc")
        self.assertIsNone(hrrr_files.training_file_for(self.cache, "20261120"))        # only a 09z file exists that day
        self.assertIsNone(hrrr_files.training_file_for(self.cache, "20260101"))

    def test_missing_folder_is_empty_not_an_error(self):
        self.assertEqual(hrrr_files.training_files(self.cache / "nope"), ({}, []))


class CreateSnapshotsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.cache = base / "hrrr"
        self.cache.mkdir()
        make_cache(self.cache)
        self.db = base / "t.db"
        for patcher in (patch.object(create_snapshots, "DB_PATH", self.db), patch.object(paths, "CACHE_HRRR_DIR", self.cache)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def rows(self):
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            return conn.execute("SELECT snapshot_date, hrrr_filename FROM snapshots ORDER BY snapshot_date").fetchall()

    def run_it(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            create_snapshots.create_snapshots_from_hrrr()
        return out.getvalue()

    def test_one_snapshot_per_date_using_the_training_file(self):
        output = self.run_it()                       # used to raise sqlite3.IntegrityError
        self.assertEqual(self.rows(), [("2026-11-12", "hrrr_20261112_12z_f04-15.nc"), ("2026-11-13", "hrrr_20261113_12z_f04-15.nc"),
                                       ("2026-11-14", "hrrr_20261114_12z_f04-15.nc"), ("2026-11-18", "hrrr_20261118_12z_f04-15.nc")])
        self.assertIn("Ignoring 4 HRRR file(s)", output)

    def test_running_again_adds_nothing_and_new_days_are_added(self):
        self.run_it()
        self.assertIn("No new HRRR files", self.run_it())
        (self.cache / "hrrr_20261119_12z_f04-15.nc").write_bytes(b"x")
        (self.cache / "hrrr_20261119_09z_f05-18.nc").write_bytes(b"x")
        self.run_it()
        self.assertEqual([r[0] for r in self.rows()][-2:], ["2026-11-18", "2026-11-19"])
        self.assertEqual(len(self.rows()), 5)

    def test_an_existing_snapshot_is_left_alone(self):
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            conn.execute("CREATE TABLE snapshots (id INTEGER PRIMARY KEY AUTOINCREMENT, snapshot_date TEXT NOT NULL UNIQUE, "
                         "hrrr_filename TEXT, is_processed INTEGER DEFAULT 0, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
            conn.execute("INSERT INTO snapshots (snapshot_date, hrrr_filename, is_processed) VALUES ('2026-11-13', 'old.nc', 1)")
            conn.commit()
        self.run_it()
        row = dict(self.rows())["2026-11-13"]
        self.assertEqual(row, "old.nc")


if __name__ == "__main__":
    unittest.main()
