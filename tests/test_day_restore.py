import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from pipeline import day_restore


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_day(source: Path, day: str, components: dict, complete=True, bad_sha_for=()):
    """components: {name: {member_name: bytes}} -> day dir with zips + manifest.json like day_archive.py writes."""
    day_dir = source / day
    day_dir.mkdir(parents=True)
    manifest = {"day": day, "complete": complete, "components": {}}
    for name, members in components.items():
        with zipfile.ZipFile(day_dir / f"{name}.zip", "w") as archive:
            for member_name, data in members.items():
                archive.writestr(member_name, data)
        manifest["components"][name] = {
            "status": "present",
            "members": [{"name": member_name, "size": len(data),
                         "sha256": "0" * 64 if member_name in bad_sha_for else _sha(data)}
                        for member_name, data in members.items()],
        }
    (day_dir / "manifest.json").write_text(json.dumps(manifest))
    return day_dir


class DayRestoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.source = root / "day-archive"
        self.data_root = root / "data"
        self.data_root.mkdir()
        patcher = patch.object(day_restore, "MANIFEST_PATH", root / "day_restore_manifest.json")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def _restore(self, **kwargs):
        return day_restore.restore(source=self.source, data_root=self.data_root, **kwargs)

    def test_extracts_training_members_into_data_root_layout(self):
        _write_day(self.source, "2026-10-11", {
            "rtma": {"cache/rtma/rtma_20261011_09z.nc": b"rtma"},
            "observations": {"archive/raw_data/raw_data_20261011.json": b"{}"},
            "ensemble": {"cache/ensemble/runs/member_a.nc": b"ens"},
        })
        totals = self._restore()
        self.assertEqual(totals["copied"], 3)
        self.assertEqual((self.data_root / "cache/rtma/rtma_20261011_09z.nc").read_bytes(), b"rtma")
        self.assertEqual((self.data_root / "cache/ensemble/runs/member_a.nc").read_bytes(), b"ens")
        self.assertTrue((self.data_root / "archive/raw_data/raw_data_20261011.json").exists())

    def test_server_upper_case_rrfs_folder_is_restored_not_silently_skipped(self):
        # The server archives RRFS as cache/RRFS/...; a case-sensitive prefix check used to drop every such member.
        _write_day(self.source, "2026-10-11", {"rrfs": {"cache/RRFS/RRFS_20261011_12z_f04-15.nc": b"rrfs"}})
        totals = self._restore()
        self.assertEqual(totals["copied"], 1)
        self.assertEqual(totals["skipped_unlisted"], 0)

    def test_skips_derived_and_members_outside_allowed_prefixes(self):
        _write_day(self.source, "2026-10-11", {
            "derived": {"gis/forecast_peak/archive/2026-10-11.tif": b"tif"},
            "rtma": {"cache/hrrr/not_an_rtma_prefix.nc": b"x"},
        })
        totals = self._restore()
        self.assertEqual(totals["copied"], 0)
        self.assertFalse((self.data_root / "gis").exists())
        self.assertFalse((self.data_root / "cache/hrrr/not_an_rtma_prefix.nc").exists())

    def test_never_overwrites_and_reports_size_differences(self):
        _write_day(self.source, "2026-10-11", {"hrrr": {"cache/hrrr/a.nc": b"new-bytes", "cache/hrrr/b.nc": b"same"}})
        (self.data_root / "cache/hrrr").mkdir(parents=True)
        (self.data_root / "cache/hrrr/a.nc").write_bytes(b"old")
        (self.data_root / "cache/hrrr/b.nc").write_bytes(b"same")
        totals = self._restore()
        self.assertEqual((totals["copied"], totals["differs"], totals["already_present"]), (0, 1, 1))
        self.assertEqual((self.data_root / "cache/hrrr/a.nc").read_bytes(), b"old")

    def test_checksum_mismatch_is_not_installed(self):
        _write_day(self.source, "2026-10-11", {"rtma": {"cache/rtma/r.nc": b"corrupt"}},
                   bad_sha_for=("cache/rtma/r.nc",))
        totals = self._restore()
        self.assertEqual((totals["copied"], totals["mismatched"]), (0, 1))
        self.assertFalse((self.data_root / "cache/rtma/r.nc").exists())
        self.assertFalse(list((self.data_root / "cache/rtma").glob("*.tmp")))

    def test_member_missing_from_manifest_is_not_extracted(self):
        day_dir = _write_day(self.source, "2026-10-11", {"rtma": {"cache/rtma/r.nc": b"x"}})
        manifest = json.loads((day_dir / "manifest.json").read_text())
        manifest["components"]["rtma"]["members"] = []
        (day_dir / "manifest.json").write_text(json.dumps(manifest))
        self.assertEqual(self._restore()["copied"], 0)

    def test_path_traversal_member_is_rejected(self):
        with patch.object(day_restore, "COMPONENT_PREFIXES", {"rtma": ("cache/rtma/",)}):
            _write_day(self.source, "2026-10-11", {"rtma": {"cache/rtma/../../escape.txt": b"x"}})
            totals = self._restore()
        self.assertEqual(totals["copied"], 0)
        self.assertFalse((self.data_root.parent / "escape.txt").exists())

    def test_oversized_nc_is_refused(self):
        _write_day(self.source, "2026-10-11", {"hrrr": {"cache/hrrr/full_conus.nc": b"x" * 64}})
        with patch.object(day_restore, "MAX_CROPPED_NC_BYTES", 32):
            totals = self._restore()
        self.assertEqual((totals["copied"], totals["refused_oversized"]), (0, 1))

    def test_dry_run_writes_nothing_but_counts(self):
        _write_day(self.source, "2026-10-11", {"rtma": {"cache/rtma/r.nc": b"x"}})
        totals = self._restore(dry_run=True)
        self.assertEqual(totals["copied"], 1)
        self.assertFalse((self.data_root / "cache").exists())
        self.assertFalse(day_restore.MANIFEST_PATH.exists())

    def test_incomplete_bundle_restores_present_components_and_is_reported(self):
        _write_day(self.source, "2026-10-11", {"rtma": {"cache/rtma/r.nc": b"x"}}, complete=False)
        totals = self._restore()
        self.assertEqual(totals["copied"], 1)
        self.assertEqual(totals["incomplete_days"], ["2026-10-11"])

    def test_only_start_end_and_limit_filters(self):
        for day in ("2026-10-10", "2026-10-11", "2026-10-12"):
            _write_day(self.source, day, {"rtma": {f"cache/rtma/{day}.nc": b"x"}})
        self.assertEqual(self._restore(start="2026-10-11", end="2026-10-11")["days"], 1)
        self.assertEqual(self._restore(limit=2, only=["rtma"])["days"], 2)
        with self.assertRaises(ValueError):
            self._restore(only=["derived"])

    def test_rerun_is_idempotent(self):
        _write_day(self.source, "2026-10-11", {"rtma": {"cache/rtma/r.nc": b"x"}})
        self._restore()
        again = self._restore()
        self.assertEqual((again["copied"], again["already_present"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
