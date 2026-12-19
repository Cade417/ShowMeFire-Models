"""The 'Train a model' guide: plain-language scorecard, readiness checks, stage descriptions."""
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import paths
from pipeline import guide

REAL_LIVE_MODEL_STATUS = guide.live_model_status          # ReadinessTests patches guide.live_model_status; this keeps the real one


class FakeManager:
    def __init__(self, holder=None, running=()):
        self._holder, self._running = holder, list(running)

    def holder(self, group):
        return self._holder

    def list(self, limit=None):
        return self._running


class FakeJob:
    def __init__(self, label="Other model", id="abc123"):
        self.label, self.id, self.status, self.kind, self.target = label, id, "running", "run", "x"

    def tail(self, n=0):
        return ""


def summary(overall=True, value=1.0, baseline=2.0, higher=False, gates=None, advisory=False):
    return {"overall_pass": overall, "generated_at": "2026-11-10T00:00:00Z", "advisory_only": advisory,
            "headline": {"name": "MAE", "value": value, "baseline": "persistence", "baseline_value": baseline, "higher_is_better": higher},
            "gates": gates if gates is not None else [{"name": "a_gate", "status": "pass", "detail": ""}], "metrics": [], "baselines": []}


class ExplainTests(unittest.TestCase):
    def test_no_report_is_not_an_error(self):
        out = guide.explain(None)
        self.assertEqual(out["level"], "none")

    def test_pass_says_how_much_better(self):
        out = guide.explain(summary(value=1.0, baseline=2.0))
        self.assertEqual(out["level"], "good")
        self.assertIn("better by 50.0%", out["lines"][0])
        self.assertIn("Passed all 1 checks", out["title"])

    def test_higher_is_better_metrics_are_judged_the_right_way_round(self):
        better = guide.explain(summary(value=0.9, baseline=0.6, higher=True))
        worse = guide.explain(summary(overall=False, value=0.5, baseline=0.6, higher=True))
        self.assertIn("is better by", better["lines"][0])
        self.assertIn("NOT better", worse["lines"][0])

    def test_failure_names_the_failed_checks(self):
        gates = [{"name": "mae_5pct_better", "status": "fail", "detail": ""}, {"name": "ok_gate", "status": "pass", "detail": ""}]
        out = guide.explain(summary(overall=False, gates=gates))
        self.assertEqual(out["level"], "bad")
        self.assertIn("1 of 2 checks failed", out["title"])
        self.assertTrue(any("mae 5pct better" in line for line in out["lines"]))

    def test_no_verdict_and_advisory(self):
        self.assertEqual(guide.explain(summary(overall=None, gates=[]))["level"], "warn")
        self.assertTrue(any("advisory" in line for line in guide.explain(summary(advisory=True))["lines"]))


class DescribeTests(unittest.TestCase):
    def test_multi_step_model_is_grouped_into_stages(self):
        info = guide.describe("fire_escape")
        self.assertTrue(info["found"])
        self.assertEqual([s["stage"] for s in info["stages"]], ["data", "build", "train", "evaluate", "register"])
        self.assertEqual(sum(len(s["steps"]) for s in info["stages"]), len(info["steps"]))
        self.assertTrue(info["can_pick_stage"])
        self.assertIn("hour", info["time"])

    def test_single_script_model_has_one_step_and_no_stage_choice(self):
        info = guide.describe("fire_outlook")
        self.assertEqual(len(info["steps"]), 1)
        self.assertFalse(info["can_pick_stage"])

    def test_fuel_moisture_trains_then_compares_with_the_live_model(self):
        info = guide.describe("fuel_moisture")
        self.assertEqual([s["stage"] for s in info["steps"]], ["train", "evaluate"])
        self.assertTrue(info["can_pick_stage"])             # so "Only re-run the test" re-scores without retraining

    def test_unknown_model(self):
        self.assertFalse(guide.describe("no_such_model")["found"])


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # Readiness for fuel_moisture asks GitHub which release is live; a test must never make that real network call.
        for patcher in (patch.object(paths, "DATA_ROOT", self.root), patch.object(guide, "live_model_status", return_value={"state": "none"})):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def levels(self, result):
        return {c["id"]: c["level"] for c in result["checks"]}

    def test_missing_inputs_block_with_the_expected_path(self):
        result = guide.readiness("fire_escape", FakeManager())
        self.assertEqual(result["verdict"], "blocked")
        needs = [c for c in result["checks"] if c["id"].startswith("needs:")]
        self.assertTrue(needs and all(c["level"] == "bad" for c in needs))
        self.assertIn(str(self.root), needs[0]["detail"])

    def test_present_inputs_pass(self):
        neris = self.root / "fire_escape" / "source" / "neris"
        neris.mkdir(parents=True)
        (neris / "neris_mo_outdoor.geojson").write_text("{}")
        (self.root / "static" / "source").mkdir(parents=True)
        (self.root / "static" / "source" / "x.tif").write_text("x")
        result = guide.readiness("fire_escape", FakeManager())
        self.assertTrue(all(c["level"] == "ok" for c in result["checks"] if c["id"].startswith("needs:")))

    def test_empty_directory_does_not_count_as_present(self):
        (self.root / "fire_labels").mkdir()
        result = guide.readiness("detection_dataset", FakeManager())
        self.assertEqual(self.levels(result)["needs:fire_labels"], "bad")

    def test_already_running_blocks_and_another_model_only_warns(self):
        blocked = guide.readiness("fire_weather_index", FakeManager(holder=FakeJob()))
        self.assertEqual(self.levels(blocked)["running"], "bad")
        warned = guide.readiness("fire_weather_index", FakeManager(running=[FakeJob("Fire escape")]))
        self.assertEqual(self.levels(warned)["busy"], "warn")

    def test_stale_data_warns_with_a_fix_and_does_not_block(self):
        feeds = [{"key": "day_restore", "label": "Nightly bundles", "latest": "2026-11-04", "age_days": 14, "pending": 0, "failed": 0, "available": True}]
        with patch.object(guide, "data_freshness", return_value=feeds):
            result = guide.readiness("fire_weather_index", FakeManager(), today=date(2026, 11, 18))
        check = next(c for c in result["checks"] if c["id"] == "fresh")
        self.assertEqual(check["level"], "warn")
        self.assertEqual(check["fix"]["key"], "day_restore")
        self.assertIn("14 days", check["title"])
        self.assertNotEqual(result["verdict"], "blocked")

    def test_recent_data_is_ok_and_no_data_at_all_warns(self):
        fresh = [{"key": "day_restore", "label": "x", "latest": "2026-11-17", "age_days": 1, "pending": 0, "failed": 0, "available": True}]
        with patch.object(guide, "data_freshness", return_value=fresh):
            self.assertEqual(self.levels(guide.readiness("fire_weather_index", FakeManager()))["fresh"], "ok")
        empty = [{"key": "day_restore", "label": "x", "latest": None, "age_days": None, "pending": 0, "failed": 0, "available": True}]
        with patch.object(guide, "data_freshness", return_value=empty):
            self.assertEqual(self.levels(guide.readiness("fire_weather_index", FakeManager()))["fresh"], "warn")

    def touch(self, rel):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    def test_freshness_comes_from_the_files_not_from_a_downloader_manifest(self):
        """Regression: a stale downloader record (2026-10-08) made the page say 41 days old while the files were current."""
        day = date(2026, 11, 17)
        self.touch(f"archive/raw_data/raw_data_{day:%Y%m%d}.json")
        self.touch(f"cache/hrrr/hrrr_{day:%Y%m%d}_12z.nc")
        self.touch(f"cache/rtma/rtma_{day:%Y%m%d}_05z.nc")
        stale_record = {"latest": "2026-10-08", "pending": 0, "failed": 0, "available": True}
        with patch("pipeline.status.source_status", return_value=stale_record):
            result = guide.readiness("fuel_moisture", FakeManager(), today=date(2026, 11, 18))
        self.assertEqual(self.levels(result)["fresh"], "ok")
        feeds = {f["key"]: f for f in guide.data_freshness(date(2026, 11, 18))}
        self.assertEqual(feeds["observations"]["age_days"], 1)

    def test_downloaded_but_unpacked_bundles_are_called_out_with_a_fix(self):
        for n in range(11, 17):
            self.touch(f"r2_pull/day-archive/2026-11-{n}/hrrr.zip")
        self.touch("cache/rtma/rtma_20261110_05z.nc")
        self.touch("archive/raw_data/raw_data_20261117.json")
        result = guide.readiness("fuel_moisture", FakeManager(), today=date(2026, 11, 18))
        waiting = next(c for c in result["checks"] if c["id"] == "waiting")
        self.assertEqual(waiting["level"], "warn")
        self.assertEqual(waiting["fix"]["key"], "day_restore")
        self.assertIn("6 downloaded", waiting["title"])

    def check_for(self, status):
        with patch.object(guide, "live_model_status", return_value=status):
            result = guide.readiness("fuel_moisture", FakeManager())
        return result, next(c for c in result["checks"] if c["id"] == "live_model")

    def test_fuel_moisture_says_which_live_model_it_will_compare_against(self):
        _, github = self.check_for({"state": "github", "label": "fuel_moisture-v2", "note": "marked live on GitHub"})
        self.assertEqual(github["level"], "ok")
        self.assertIn("fuel_moisture-v2 (marked live on GitHub)", github["title"])
        _, named = self.check_for({"state": "env", "label": "fuel_moisture-v1"})
        self.assertEqual(named["level"], "ok")

    def test_no_live_marker_or_no_github_is_a_warning_not_a_stop(self):
        result, none = self.check_for({"state": "none"})
        self.assertEqual(none["level"], "warn")
        self.assertIn("NOT compared", none["detail"])
        self.assertNotEqual(result["verdict"], "blocked")
        _, unknown = self.check_for({"state": "unknown", "reason": "gh is not signed in"})
        self.assertEqual(unknown["level"], "warn")
        self.assertIn("gh is not signed in", unknown["detail"])

    def test_live_model_status_prefers_the_env_variable_caches_and_survives_github_failing(self):
        from pipelines import compare_fuel_moisture as compare
        guide._LIVE_CACHE.update(at=0.0, value=None)
        with patch.dict("os.environ", {"SMF_FUEL_INCUMBENT": "tag-from-env"}):
            self.assertEqual(REAL_LIVE_MODEL_STATUS(), {"state": "env", "label": "tag-from-env"})
        with patch.dict("os.environ", {"SMF_FUEL_INCUMBENT": ""}):
            with patch.object(compare, "live_model_info", return_value={"label": "fuel_moisture-v2", "note": "marked live on GitHub"}) as ask:
                first, second = REAL_LIVE_MODEL_STATUS(), REAL_LIVE_MODEL_STATUS()
            self.assertEqual(first["state"], "github")
            self.assertEqual(ask.call_count, 1)                      # the second call came from the cache
            guide._LIVE_CACHE.update(at=0.0, value=None)
            with patch.object(compare, "live_model_info", side_effect=compare.CompareError("offline")):
                self.assertEqual(REAL_LIVE_MODEL_STATUS()["state"], "unknown")
            guide._LIVE_CACHE.update(at=0.0, value=None)
            with patch.object(compare, "live_model_info", return_value=None):
                self.assertEqual(REAL_LIVE_MODEL_STATUS(), {"state": "none"})
        guide._LIVE_CACHE.update(at=0.0, value=None)

    def test_days_downloaded_but_not_in_the_training_table_are_called_out(self):
        import contextlib
        import sqlite3

        db = self.root / "t.db"
        with contextlib.closing(sqlite3.connect(db)) as connection:
            connection.execute("CREATE TABLE snapshots (id INTEGER PRIMARY KEY, snapshot_date TEXT, is_processed INTEGER)")
            connection.executemany("INSERT INTO snapshots (snapshot_date, is_processed) VALUES (?, ?)",
                                   [("2026-08-17", 0), ("2026-09-01", 0), ("2026-10-27", 0), ("2026-11-10", 1), ("2014-09-01", 0)])
            connection.commit()
        with patch.object(paths, "DB_PATH", db):
            found = guide.unmined_days(date(2026, 11, 18))
            result = guide.readiness("fuel_moisture", FakeManager(), today=date(2026, 11, 18))
        self.assertEqual(found, {"count": 3, "first": "2026-08-17", "last": "2026-10-27"})        # 2014 is outside the 400-day horizon
        check = next(c for c in result["checks"] if c["id"] == "unmined")
        self.assertEqual(check["level"], "warn")
        self.assertIn("3 downloaded day(s)", check["title"])
        with patch.object(paths, "DB_PATH", self.root / "missing.db"):
            self.assertIsNone(guide.unmined_days(date(2026, 11, 18)))

    def test_historical_models_skip_the_freshness_check(self):
        result = guide.readiness("fire_risk_fusion", FakeManager())
        self.assertNotIn("fresh", self.levels(result))

    def test_unknown_or_unrunnable_model_is_blocked_with_a_reason(self):
        for name in ("fuel_moisture_spatial", "detection_confidence"):
            result = guide.readiness(name, FakeManager())
            self.assertEqual(result["verdict"], "blocked")
            self.assertTrue(result["checks"][0]["detail"])

    def test_latest_date_parsing(self):
        self.assertEqual(guide._latest_date(r"D:\x\cache\rtma\rtma_20261104_05z.nc"), date(2026, 11, 4))
        self.assertEqual(guide._latest_date("2026-10-08"), date(2026, 10, 8))
        self.assertEqual(guide._latest_date("20260810.zip"), date(2026, 8, 10))
        self.assertIsNone(guide._latest_date("nothing here"))
        self.assertIsNone(guide._latest_date("2026-13-45"))


if __name__ == "__main__":
    unittest.main()
