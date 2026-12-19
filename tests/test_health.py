"""Data health: freshness judged from file names on disk."""
import json
import tempfile
import unittest
import urllib.error
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from pipeline import health

TODAY = date(2026, 11, 18)


def touch(path: Path, size=10):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


class HealthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def days(self, rel, pattern, days, ext=".json"):
        for d in days:
            touch(self.root / rel / pattern.format(d=d.strftime("%Y%m%d"), iso=d.isoformat()))

    def run_health(self):
        with patch.object(health, "tracker_notes", lambda rows: None):
            return health.build(self.root, TODAY)

    def row(self, report, key):
        return next(r for r in report["datasets"] if r["key"] == key)

    def test_current_dataset_is_up_to_date(self):
        self.days("archive/raw_data", "raw_data_{d}.json", [TODAY - timedelta(days=n) for n in range(1, 40)])
        row = self.row(self.run_health(), "observations")
        self.assertEqual(row["status"], "current")
        self.assertEqual(row["last"], "2026-11-17")
        self.assertEqual(row["present_last_30"], 29)          # today itself has no file
        self.assertEqual(row["missing_ranges"], [])           # nothing missing between the first day and the newest

    def test_behind_and_stale_thresholds(self):
        self.days("cache/hrrr", "hrrr_{d}_12z.nc", [TODAY - timedelta(days=10)])
        self.days("cache/rtma", "rtma_{d}_05z.nc", [TODAY - timedelta(days=40)])
        report = self.run_health()
        self.assertEqual(self.row(report, "hrrr")["status"], "behind")
        self.assertEqual(self.row(report, "rtma")["status"], "stale")
        self.assertEqual(report["summary"]["level"], "bad")

    def test_gap_in_the_middle_is_reported_as_a_range(self):
        have = [TODAY - timedelta(days=n) for n in range(1, 60) if not 20 <= n <= 30]
        self.days("cache/rtma", "rtma_{d}_05z.nc", have)
        row = self.row(self.run_health(), "rtma")
        gap = [r for r in row["missing_ranges"] if r["days"] == 11]
        self.assertEqual(len(gap), 1)
        self.assertEqual((gap[0]["start"], gap[0]["end"]), ((TODAY - timedelta(days=30)).isoformat(), (TODAY - timedelta(days=20)).isoformat()))
        self.assertTrue(any("11 days" in n["text"] for n in row["notes"]))

    def test_backup_and_manifest_files_are_ignored_for_dates(self):
        self.days("cache/rrfs", "rrfs_{d}_00z.nc", [TODAY - timedelta(days=60)])
        touch(self.root / "cache/rrfs/backfill_manifest.json.bak-20261105")
        touch(self.root / "cache/rrfs/backfill_manifest.json")
        row = self.row(self.run_health(), "rrfs")
        self.assertEqual(row["last"], (TODAY - timedelta(days=60)).isoformat())     # not 2026-11-05
        self.assertEqual(row["files"], 1)

    def test_macos_metadata_files_are_not_counted_as_data(self):
        self.days("archive/raw_data", "raw_data_{d}.json", [TODAY - timedelta(days=5)])
        touch(self.root / "archive/raw_data/._raw_data_20261117.json")        # junk beside a day that has no real file
        touch(self.root / "cache/hrrr/._hrrr_20261118_12z_f04-15.nc")
        report = self.run_health()
        row = self.row(report, "observations")
        self.assertEqual(row["files"], 1)
        self.assertEqual(row["last"], (TODAY - timedelta(days=5)).isoformat())     # not 2026-11-17 from the junk file
        self.assertEqual(self.row(report, "hrrr")["status"], "empty")

    def test_files_dated_before_the_source_existed_or_in_the_future_are_flagged(self):
        touch(self.root / "cache/rrfs/RRFS_20260212_12z_f04-15.nc")
        touch(self.root / "cache/rrfs/rrfs_20260915_00z.nc")
        touch(self.root / "cache/hrrr/hrrr_20270101_00z.nc")
        rrfs_spec = next(s for s in health.DATASETS if s["key"] == "rrfs")
        self.assertNotIn("earliest", rrfs_spec)          # RRFS has a 2023+ prototype archive, so an old date is not wrong by itself
        with patch.dict(rrfs_spec, {"earliest": "2026-08-12"}):    # the mechanism still works for a source that does have a start date
            report = self.run_health()
        notes = " ".join(n["text"] for n in self.row(report, "rrfs")["notes"])
        self.assertIn("before 2026-08-12", notes)
        self.assertIn("mis-dated", notes)
        self.assertTrue(any(n["level"] == "bad" and "future" in n["text"] for n in self.row(report, "hrrr")["notes"]))

    def test_undated_files_are_counted_not_ignored(self):
        touch(self.root / "cache/hrrr/readme_notes.nc")
        self.days("cache/hrrr", "hrrr_{d}_00z.nc", [TODAY - timedelta(days=1)])
        row = self.row(self.run_health(), "hrrr")
        self.assertEqual(row["undated"], 1)
        self.assertTrue(any("no date" in n["text"] for n in row["notes"]))

    def test_missing_folder_and_empty_folder(self):
        (self.root / "cache" / "ensemble").mkdir(parents=True)
        report = self.run_health()
        self.assertEqual(self.row(report, "hrrr")["status"], "missing")
        self.assertEqual(self.row(report, "ensemble")["status"], "empty")

    def test_historical_dataset_age_is_not_a_problem(self):
        self.days("archive_zips", "{d}.zip", [TODAY - timedelta(days=100)])
        row = self.row(self.run_health(), "legacy_zips")
        self.assertEqual(row["status"], "historical")
        self.assertEqual(self.run_health()["summary"]["counts"]["stale"], 0)

    def test_bundles_use_the_folder_date_and_waiting_ones_are_found(self):
        for n in range(1, 8):
            d = TODAY - timedelta(days=n)
            touch(self.root / "r2_pull/day-archive" / d.isoformat() / "hrrr.zip")
        self.days("cache/rtma", "rtma_{d}_05z.nc", [TODAY - timedelta(days=n) for n in range(5, 30)])
        report = self.run_health()
        self.assertEqual(self.row(report, "bundles")["last"], "2026-11-17")
        waiting = report["waiting"]
        self.assertEqual(waiting["count"], 4)                    # 11-14 .. 11-17 are newer than the newest unpacked RTMA (11-13)
        self.assertEqual((waiting["first"], waiting["last"]), ("2026-11-14", "2026-11-17"))
        self.assertEqual(waiting["fix"]["key"], "day_restore")

    def test_nothing_waiting_when_everything_is_unpacked(self):
        touch(self.root / "r2_pull/day-archive/2026-11-10/hrrr.zip")
        self.days("cache/rtma", "rtma_{d}_05z.nc", [date(2026, 11, 10)])
        self.assertIsNone(self.run_health()["waiting"])

    def test_tracker_disagreement_is_explained(self):
        self.days("cache/hrrr", "hrrr_{d}_00z.nc", [TODAY - timedelta(days=1)])
        fake = {"latest": "2026-10-07T12:00:00+00:00"}
        with patch("pipeline.status.source_status", return_value=fake):
            report = health.build(self.root, TODAY)
        row = self.row(report, "hrrr")
        self.assertEqual(row["tracker_latest"], "2026-10-07")
        self.assertTrue(any("trust the files" in n["text"] for n in row["notes"]))

    def test_summary_levels(self):
        for rel, pattern in (("archive/raw_data", "raw_data_{d}.json"), ("cache/hrrr", "hrrr_{d}_00z.nc"), ("cache/rtma", "rtma_{d}_05z.nc"),
                             ("cache/ensemble", "ens_{d}_00z.nc"), ("cache/rrfs", "rrfs_{d}_00z.nc"), ("archive/forecasts", "forecast_{d}.json"),
                             ("r2_pull/day-archive", None)):
            if pattern:
                self.days(rel, pattern, [TODAY - timedelta(days=n) for n in range(1, 40)])
        for n in range(1, 40):
            touch(self.root / "r2_pull/day-archive" / (TODAY - timedelta(days=n)).isoformat() / "hrrr.zip")
        report = self.run_health()
        self.assertEqual(report["summary"]["level"], "good")
        self.assertEqual(report["summary"]["counts"]["current"], 7)

    def test_models_the_server_has_not_started_keeping_are_neutral_not_a_problem(self):
        for rel, pattern in (("archive/raw_data", "raw_data_{d}.json"), ("cache/hrrr", "hrrr_{d}_00z.nc"), ("cache/rtma", "rtma_{d}_05z.nc"),
                             ("cache/ensemble", "ens_{d}_00z.nc"), ("cache/rrfs", "rrfs_{d}_00z.nc"), ("archive/forecasts", "forecast_{d}.json")):
            self.days(rel, pattern, [TODAY - timedelta(days=n) for n in range(1, 40)])
        for n in range(1, 40):
            touch(self.root / "r2_pull/day-archive" / (TODAY - timedelta(days=n)).isoformat() / "hrrr.zip")
        report = self.run_health()
        for key in ("gefs", "nbm", "mrms"):
            row = self.row(report, key)
            self.assertEqual(row["status"], "not_started", key)
            self.assertEqual(row["headline"], "Not collected yet")
        self.assertEqual(report["summary"]["level"], "good")           # three not-yet-started models do not turn it red
        self.assertEqual(report["summary"]["counts"]["missing"], 0)
        # once the first file arrives they are judged like any daily dataset
        touch(self.root / "cache/nbm/nbm_20261117_13z_f03-72.nc")
        self.assertEqual(self.row(self.run_health(), "nbm")["status"], "current")

    def test_cached_scan_is_reused_and_refresh_forces_a_new_one(self):
        with patch.object(health, "build", return_value={"root": str(health.paths.DATA_ROOT), "n": 1}) as build:
            health._cache.update(at=0.0, data=None)
            health.cached()
            health.cached()
            self.assertEqual(build.call_count, 1)
            health.cached(refresh=True)
            self.assertEqual(build.call_count, 2)

    def test_parse_date(self):
        self.assertEqual(health.parse_date("rtma_20261104_05z.nc"), date(2026, 11, 4))
        self.assertEqual(health.parse_date("2026-10-08"), date(2026, 10, 8))
        self.assertIsNone(health.parse_date("hrrr_123456789.nc"))        # a long number is not a date
        self.assertIsNone(health.parse_date("20261399"))


class CloudflareProbeTests(unittest.TestCase):
    def reply(self, payload):
        response = MagicMock()
        response.read.return_value = json.dumps(payload).encode()
        response.__enter__.return_value = response
        return response

    def test_ok_summary(self):
        payload = {"has_inventory": True, "stale": False, "age_seconds": 60, "groups": {},
                   "total": {"r2_bytes": 100, "r2_files": 4, "local_bytes": 90, "only_r2_bytes": 10, "free_bytes": 80, "free_files": 3, "free_size_only_bytes": 0}}
        with patch("urllib.request.urlopen", return_value=self.reply(payload)):
            out = health.cloudflare("http://127.0.0.1:9")
        self.assertEqual((out["state"], out["free_bytes"], out["only_r2_bytes"]), ("ok", 80, 10))

    def test_old_manager_offline_and_error_are_told_apart(self):
        err = lambda code: urllib.error.HTTPError("u", code, "x", {}, None)          # noqa: E731
        with patch("urllib.request.urlopen", side_effect=err(404)):
            self.assertEqual(health.cloudflare("http://127.0.0.1:9")["state"], "old_manager")
        with patch("urllib.request.urlopen", side_effect=err(500)):
            self.assertEqual(health.cloudflare("http://127.0.0.1:9")["state"], "error")
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
            self.assertEqual(health.cloudflare("http://127.0.0.1:9")["state"], "offline")


if __name__ == "__main__":
    unittest.main()
