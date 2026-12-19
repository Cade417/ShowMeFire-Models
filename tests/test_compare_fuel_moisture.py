"""Head-to-head scoring of a fuel_moisture candidate against the live model, on the same rows."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import xgboost as xgb

import paths
from pipeline import frozen_test
from pipelines import compare_fuel_moisture as cmp

FEATURES = ["temp_c", "rel_humidity", "wind_speed_ms"]
PRECIP = ["precip_6h", "hours_since_rain"]


def make_frame(rows=6000, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"obs_time": pd.date_range("2025-07-01", periods=rows, freq="h", tz="UTC"),
                          "temp_c": rng.normal(20, 8, rows), "rel_humidity": rng.uniform(15, 95, rows), "wind_speed_ms": rng.gamma(2, 2, rows),
                          "precip_6h": rng.gamma(0.3, 1.0, rows) * (rng.random(rows) < 0.2), "hours_since_rain": rng.uniform(0, 48, rows)})
    frame["target_fm"] = (4 + 0.12 * frame.rel_humidity - 0.08 * frame.temp_c - 0.1 * frame.wind_speed_ms
                          + 2.5 * frame.precip_6h.clip(0, 4) - 0.02 * frame.hours_since_rain + rng.normal(0, 0.8, rows)).clip(2, 40)
    return frame


def fit(frame, features, path, n_estimators=200, max_depth=4):
    cut = int(len(frame) * 0.8)
    model = xgb.XGBRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.1, random_state=0)
    model.fit(frame[features].iloc[:cut], frame["target_fm"].iloc[:cut])
    model.save_model(str(path))
    return Path(path)


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.object(frozen_test, "manifest_path", lambda family: self.dir / f"{family}_frozen.json")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.frame = make_frame()
        self.good = fit(self.frame, FEATURES + PRECIP, self.dir / "good.json")                       # sees the rain features
        self.weak = fit(self.frame, FEATURES, self.dir / "weak.json", n_estimators=40, max_depth=2)  # older, simpler model

    def run_compare(self, candidate=None, incumbent=None, frame=None, **incumbent_extra):
        return cmp.compare({"path": candidate or self.good, "version": "beta.test"},
                           {"path": incumbent or self.weak, "source": "test", "label": "live", "training_end": None, **incumbent_extra},
                           self.frame if frame is None else frame)

    def gate(self, report, name):
        return next(g for g in report["gates"] if g["name"] == name)

    def test_holdout_is_the_frozen_test_set_the_trainer_scores_on(self):
        rows, extreme, info = cmp.holdout_rows(self.frame.sample(frac=1, random_state=3))
        days = pd.to_datetime(rows["obs_time"], utc=True).dt.date
        record = frozen_test.load_or_create("fuel_moisture", self.frame)
        parts = frozen_test.split(self.frame, record)
        self.assertEqual(sorted({d.isoformat() for d in days}), parts["test_days"])
        self.assertEqual(len(rows), int(parts["test"].sum()))
        self.assertEqual(len(extreme), len(rows))
        self.assertAlmostEqual(info["days"]["test"] / (info["days"]["test"] + info["days"]["train"] + info["days"]["purge"]), 0.25, delta=0.08)

    def test_a_clearly_better_candidate_passes_every_gate_it_can(self):
        report = self.run_compare()
        self.assertLess(report["scores"]["candidate"], report["scores"]["live_model"])
        self.assertTrue(report["overall_pass"], report["failed_gates"])
        self.assertEqual(self.gate(report, "live_model_had_not_seen_these_rows")["status"], "deferred")   # training window unknown
        self.assertEqual(self.gate(report, "improvement_is_not_just_luck_of_the_weather")["status"], "pass")
        self.assertIn("held-out rows", report["plain_summary"])

    def test_the_same_model_twice_is_not_an_improvement(self):
        report = self.run_compare(candidate=self.good, incumbent=self.good)
        self.assertFalse(report["overall_pass"])
        self.assertIn("mae_1pct_better", report["failed_gates"])
        self.assertIn("improvement_is_not_just_luck_of_the_weather", report["failed_gates"])
        self.assertAlmostEqual(report["scores"]["candidate"], report["scores"]["live_model"])

    def test_a_worse_candidate_fails(self):
        report = self.run_compare(candidate=self.weak, incumbent=self.good)
        self.assertFalse(report["overall_pass"])
        self.assertIn("mae_1pct_better", report["failed_gates"])

    def test_dry_rows_are_chosen_by_the_live_models_prediction_not_by_the_answer(self):
        report = self.run_compare()
        holdout = cmp.holdout_rows(self.frame)[0].dropna(subset=["target_fm"])
        live, features = cmp.load_model(self.weak)
        predicted = cmp.predict(live, features, holdout)
        gate = self.gate(report, "dry_fuel_mae_no_worse")
        self.assertEqual(gate["rows"], int((predicted <= 10).sum()))
        self.assertNotEqual(gate["rows"], int((holdout["target_fm"] <= 10).sum()))      # the old, answer-based count
        self.assertIn("live model predicts", gate["note"])

    def test_a_few_weeks_of_rows_is_not_enough_days(self):
        report = self.run_compare()
        self.assertEqual(self.gate(report, "enough_different_days")["status"], "pass")          # 50 days of hourly rows
        cutoff = self.frame["obs_time"].iloc[int(len(self.frame) * 0.9)]
        short = self.run_compare(training_end=cutoff.isoformat())                                # ~25 days left
        self.assertEqual(self.gate(short, "enough_different_days")["status"], "fail")
        self.assertIn("enough_different_days", short["failed_gates"])
        self.assertLess(short["holdout"]["days_scored"], cmp.MIN_DAYS)

    def test_each_model_is_scored_with_its_own_features(self):
        report = self.run_compare()
        self.assertEqual(report["live_model"]["features"], FEATURES)
        self.assertEqual(report["candidate"]["features"], FEATURES + PRECIP)

    def test_rows_the_live_model_was_trained_on_are_left_out(self):
        cutoff = self.frame["obs_time"].iloc[int(len(self.frame) * 0.9)]
        report = self.run_compare(training_end=cutoff.isoformat())
        self.assertEqual(self.gate(report, "live_model_had_not_seen_these_rows")["status"], "pass")
        holdout = report["holdout"]
        self.assertLess(holdout["rows_scored"], holdout["rows_in_holdout"])
        self.assertEqual(holdout["rows_scored"], holdout["rows_after_live_training_end"])

    def test_days_the_live_model_recorded_as_held_out_count_even_before_its_training_end(self):
        rows, _, _ = cmp.holdout_rows(self.frame)
        days = sorted({d.strftime("%Y-%m-%d") for d in pd.to_datetime(rows["obs_time"], utc=True)})
        late = self.frame["obs_time"].max().isoformat()
        without = None
        with self.assertRaises(cmp.CompareError):                      # training end at the very end: nothing is unseen
            without = self.run_compare(training_end=late)
        report = self.run_compare(training_end=late, frozen_test_days=days)
        self.assertIsNone(without)
        self.assertEqual(report["holdout"]["rows_scored"], len(rows))
        self.assertEqual(self.gate(report, "live_model_had_not_seen_these_rows")["status"], "pass")
        self.assertIn("held out", self.gate(report, "live_model_had_not_seen_these_rows")["note"])

    def test_the_report_carries_the_candidates_own_exam_and_the_extreme_weather_gate(self):
        report = self.run_compare()
        exam = report["frozen_test"]["candidate_exam"]
        self.assertEqual(exam["rows"], int(self.frame.shape[0] and report["frozen_test"]["rows"]["test"]))
        self.assertIsNotNone(exam["typical"])
        self.assertIsNotNone(exam["extreme"])
        self.assertAlmostEqual(exam["balanced_mae"], 0.5 * exam["typical"]["mae"] + 0.5 * exam["extreme"]["mae"])
        self.assertIn(self.gate(report, "extreme_weather_mae_no_worse")["status"], ("pass", "fail"))
        self.assertIn("balanced", report["metrics"]["stress"])

    def test_too_few_unseen_rows_fails_and_none_left_is_an_error(self):
        rows, _, _ = cmp.holdout_rows(self.frame)
        late = rows["obs_time"].iloc[-300].isoformat()
        report = self.run_compare(training_end=late)
        self.assertIn("enough_rows", report["failed_gates"])
        with self.assertRaises(cmp.CompareError):
            self.run_compare(training_end=(self.frame["obs_time"].max() + pd.Timedelta(days=1)).isoformat())

    def test_a_table_missing_the_models_columns_is_a_plain_error(self):
        with self.assertRaises(cmp.CompareError) as context:
            self.run_compare(frame=self.frame.drop(columns=["hours_since_rain"]))
        self.assertIn("hours_since_rain", str(context.exception))

    def test_a_file_that_is_not_a_model_is_a_plain_error(self):
        junk = self.dir / "junk.json"
        junk.write_text(json.dumps({"hello": "world"}))
        with self.assertRaises(cmp.CompareError):
            cmp.load_model(junk)

    def test_bootstrap_range_is_zero_for_identical_errors_and_excludes_zero_for_a_real_gain(self):
        rng = np.random.default_rng(1)
        days = np.repeat(np.arange(60), 24)
        base = rng.gamma(2, 1, len(days))
        self.assertEqual(cmp.paired_bootstrap(base, base.copy(), days), (0.0, 0.0, 0.0))
        _, _, high = cmp.paired_bootstrap(base * 0.7, base, days)
        self.assertLess(high, 0)
        # two unrelated noisy copies of the same thing are a tie, and a tie must not be declared a win
        a, b = np.abs(base + rng.normal(0, 1.0, len(base))), np.abs(base + rng.normal(0, 1.0, len(base)))
        _, low, high = cmp.paired_bootstrap(a, b, days)
        self.assertLess(low, 0 if high > 0 else 1)
        self.assertGreater(high, -0.05)

    def test_training_end_is_found_in_nested_release_metadata(self):
        meta = {"model": "fuel_moisture", "metadata": {"feature_schema_version": "2.0.0", "training_window": {"start": "2025-07-13", "end": "2026-08-10T00:00:00+00:00"}}}
        self.assertEqual(cmp.find_training_end(meta), "2026-08-10T00:00:00+00:00")
        self.assertIsNone(cmp.find_training_end({"nothing": {"here": 1}}))

    def test_a_downloaded_release_folder_yields_the_model_and_its_training_end(self):
        folder = self.dir / "release"
        folder.mkdir()
        (folder / "model.json").write_bytes(self.weak.read_bytes())
        (folder / "release_metadata.json").write_text(json.dumps({"metadata": {"training_window": {"end": "2026-08-01"}}}))
        found = cmp.from_folder(folder, "GitHub release x", "x")
        self.assertEqual(found["path"].name, "model.json")
        self.assertEqual(found["training_end"], "2026-08-01")

    def test_a_folder_with_no_model_is_a_plain_error(self):
        empty = self.dir / "empty"
        empty.mkdir()
        (empty / "notes.json").write_text("{}")
        with self.assertRaises(cmp.CompareError):
            cmp.from_folder(empty, "s", "l")


class LiveReleaseChoiceTests(unittest.TestCase):
    def test_the_live_release_is_the_newest_one_that_is_not_a_pre_release(self):
        releases = [{"tagName": "fuel_moisture-v1", "isPrerelease": False, "publishedAt": "2026-06-01T00:00:00Z"},
                    {"tagName": "fuel_moisture-v3", "isPrerelease": True, "publishedAt": "2026-09-01T00:00:00Z"},
                    {"tagName": "fuel_moisture-v2", "isPrerelease": False, "publishedAt": "2026-08-01T00:00:00Z"}]
        tag, note = cmp.live_release_tag(releases=releases)
        self.assertEqual(tag, "fuel_moisture-v2")
        self.assertIn("one of 2", note)                         # two are marked live: say so, use the newest
        self.assertIsNone(cmp.live_release_tag(releases=[{"tagName": "x", "isPrerelease": True, "publishedAt": "2026-01-01T00:00:00Z"}]))
        self.assertIsNone(cmp.live_release_tag(releases=[]))


class LiveRecordTests(unittest.TestCase):
    """live.json (written by the server) decides what is live; the pre-release flag is only the fallback."""

    ENTRY = {"identity": "fuel_moisture@2026.08.16-7dd24676", "sha256": "7dd2467624e9a3303f2ea460a16070f8746558581fe3d2698922ecfb8dee735d",
             "server_version": "1.0.1", "source_release_tag": "fuel_moisture-v0.0.1-beta.6", "asset": None}

    def test_live_json_names_the_model_and_beats_the_prerelease_flag(self):
        record = {"families": {"fuel_moisture": self.ENTRY}}
        releases = [{"tagName": "fuel_moisture-v9", "isPrerelease": False, "publishedAt": "2026-11-01T00:00:00Z"}]
        info = cmp.live_model_info("fuel_moisture", record=record, releases=releases)
        self.assertEqual((info["tag"], info["source"], info["label"]), ("fuel_moisture-v0.0.1-beta.6", "live.json", "fuel_moisture@2026.08.16-7dd24676"))
        self.assertEqual(info["sha256"], self.ENTRY["sha256"])

    def test_a_server_trained_live_model_is_found_by_its_asset(self):
        record = {"families": {"fuel_moisture": {**self.ENTRY, "source_release_tag": None, "asset": "fuel_moisture-2026.10.03-7dd24676.json"}}}
        info = cmp.live_model_info("fuel_moisture", record=record)
        self.assertIsNone(info["tag"])
        self.assertEqual(info["asset"], "fuel_moisture-2026.10.03-7dd24676.json")

    def test_without_a_record_it_falls_back_to_the_release_marked_live(self):
        releases = [{"tagName": "fuel_moisture-v1", "isPrerelease": False, "publishedAt": "2026-08-16T00:00:00Z"}]
        info = cmp.live_model_info("fuel_moisture", record={"families": {}}, releases=releases)
        self.assertEqual((info["tag"], info["source"]), ("fuel_moisture-v1", "pre-release flag"))
        self.assertIn("no live.json yet", info["note"])
        self.assertIsNone(cmp.live_model_info("fuel_moisture", record={"families": {}}, releases=[]))

    def test_another_familys_entry_is_not_used(self):
        info = cmp.live_model_info("fuel_moisture", record={"families": {"fire_danger": self.ENTRY}}, releases=[])
        self.assertIsNone(info)

    def test_read_live_record_handles_missing_corrupt_and_good_files(self):
        from types import SimpleNamespace
        def make(content, code=0):
            def run(args, timeout):
                if content is not None:
                    (Path(args[args.index("--dir") + 1]) / "live.json").write_bytes(content)
                return SimpleNamespace(returncode=code, stderr="", stdout="")
            return run
        with patch.dict(os.environ, {"SMF_GITHUB_REPO": "o/r"}):
            self.assertEqual(cmp.read_live_record(run=make(b'{"families": {}}'))["families"], {})
            self.assertIsNone(cmp.read_live_record(run=make(b"not json")))
            self.assertIsNone(cmp.read_live_record(run=make(None, code=1)))
            self.assertIsNone(cmp.read_live_record(run=make(b"[1,2]")))

    def test_a_downloaded_model_that_does_not_match_the_recorded_checksum_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(paths, "DATA_ROOT", Path(tmp)):
            folder = Path(tmp) / "incumbent_cache" / "fuel_moisture-v0.0.1-beta.6"
            folder.mkdir(parents=True)
            weak = fit(make_frame(), FEATURES, folder / "model.json", n_estimators=10, max_depth=2)
            good_sha = cmp.sha256_of(weak)
            info = {"label": "x", "tag": "fuel_moisture-v0.0.1-beta.6", "asset": None, "sha256": good_sha, "source": "live.json"}
            self.assertEqual(cmp.fetch_live(info)["path"], weak)                       # matches: accepted
            with self.assertRaises(cmp.CompareError) as context:
                cmp.fetch_live({**info, "sha256": "0" * 64})
            self.assertIn("does not match the checksum", str(context.exception))


class MainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        (self.dir / "reports").mkdir()
        (self.dir / "training").mkdir()
        frame = make_frame()
        frame.to_csv(self.dir / "training" / "final_training_data.csv", index=False)
        self.good = fit(frame, FEATURES + PRECIP, self.dir / "good.json")
        self.weak = fit(frame, FEATURES, self.dir / "weak.json", n_estimators=40, max_depth=2)
        env = {k: v for k, v in os.environ.items() if k != "SMF_FUEL_INCUMBENT"}
        env["SMF_GITHUB_REPO"] = "owner/models"
        self.releases = []                                           # what the (mocked) GitHub says; never the real one
        self.live_record = None                                      # the mocked live.json (None = the server has not written one)
        for patcher in (patch.object(paths, "REPORTS_DIR", self.dir / "reports"), patch.object(paths, "TRAINING_DATA_DIR", self.dir / "training"),
                        patch.object(paths, "DATA_ROOT", self.dir), patch.dict(os.environ, env, clear=True),
                        patch.object(cmp, "list_releases", side_effect=lambda repo, timeout=60: self.releases),
                        patch.object(cmp, "read_live_record", side_effect=lambda *a, **k: self.live_record)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = cmp.main(list(argv))
        return code, out.getvalue()

    def written(self):
        return json.loads((self.dir / "reports" / "fuel_moisture_head_to_head.json").read_text())

    def test_end_to_end_writes_a_report_the_scorecard_adapter_reads(self):
        from smf import report as scorecard
        code, output = self.run_main("--candidate-file", str(self.good), "--incumbent-file", str(self.weak))
        self.assertEqual(code, 0, output)
        self.assertIn("match this to the server", output)
        written = self.written()
        self.assertTrue(written["overall_pass"])
        summary = scorecard.from_gates(written, self.dir / "reports" / "fuel_moisture_head_to_head.json")
        self.assertIs(summary["overall_pass"], True)
        self.assertTrue(scorecard.beats_baseline(summary["headline"]))
        self.assertEqual(summary["baselines"][0]["name"], "live_model")

    def test_no_live_model_named_is_a_deferred_report_not_a_failure(self):
        code, output = self.run_main("--candidate-file", str(self.good))
        self.assertEqual(code, 0)
        written = self.written()
        self.assertIsNone(written["overall_pass"])
        self.assertEqual(written["gates"][0]["status"], "deferred")
        self.assertIn("SMF_FUEL_INCUMBENT", written["gates"][0]["note"])

    def test_missing_files_are_plain_messages_with_exit_code_2(self):
        code, output = self.run_main("--candidate-file", str(self.dir / "nope.json"))
        self.assertEqual(code, 2)
        self.assertIn("not found", output)
        code, _ = self.run_main("--candidate-file", str(self.good), "--incumbent-file", str(self.dir / "nope.json"))
        self.assertEqual(code, 2)

    def release_folder(self, tag):
        folder = self.dir / "incumbent_cache" / tag
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.json").write_bytes(self.weak.read_bytes())
        (folder / "metadata.json").write_text(json.dumps({"model_metadata": {"training_window": {"end": "2025-07-02T00:00:00+00:00"}}}))

    def test_with_nothing_named_the_release_github_marks_live_is_used(self):
        self.releases = [{"tagName": "fuel_moisture-v1", "isPrerelease": True, "publishedAt": "2026-08-01T00:00:00Z"},
                         {"tagName": "fuel_moisture-v2", "isPrerelease": False, "publishedAt": "2026-08-16T00:00:00Z"}]
        self.release_folder("fuel_moisture-v2")          # already downloaded, so no `gh release download` is attempted
        code, output = self.run_main("--candidate-file", str(self.good))
        self.assertEqual(code, 0, output)
        written = self.written()
        self.assertIsNotNone(written["overall_pass"])
        self.assertEqual(written["live_model"]["label"], "fuel_moisture-v2")
        self.assertIn("pre-release flag", written["live_model"]["source"])

    def test_live_json_decides_when_the_server_has_written_one(self):
        self.releases = [{"tagName": "fuel_moisture-v9", "isPrerelease": False, "publishedAt": "2026-11-01T00:00:00Z"}]   # a decoy
        self.live_record = {"families": {"fuel_moisture": {"identity": "fuel_moisture@2026.08.16-aaaaaaaa", "sha256": None,
                                                           "source_release_tag": "fuel_moisture-v2", "server_version": "1.0.1"}}}
        self.release_folder("fuel_moisture-v2")
        code, output = self.run_main("--candidate-file", str(self.good))
        self.assertEqual(code, 0, output)
        written = self.written()
        self.assertTrue(written["live_model"]["source"].startswith("live.json"))
        self.assertIn("fuel_moisture@2026.08.16-aaaaaaaa", written["live_model"]["source"])

    def test_an_explicit_choice_beats_the_github_marker(self):
        self.releases = [{"tagName": "fuel_moisture-v2", "isPrerelease": False, "publishedAt": "2026-08-16T00:00:00Z"}]
        code, _ = self.run_main("--candidate-file", str(self.good), "--incumbent-file", str(self.weak))
        self.assertEqual(code, 0)
        self.assertEqual(self.written()["live_model"]["source"], "file")

    def test_when_every_release_is_a_pre_release_the_report_says_so_and_does_not_guess(self):
        self.releases = [{"tagName": "fuel_moisture-v1", "isPrerelease": True, "publishedAt": "2026-08-16T00:00:00Z"}]
        code, output = self.run_main("--candidate-file", str(self.good))
        self.assertEqual(code, 0)
        written = self.written()
        self.assertIsNone(written["overall_pass"])
        self.assertIn("does not say which fuel_moisture model is live", written["gates"][0]["note"])

    def test_not_being_able_to_ask_github_is_reported_not_fatal(self):
        with patch.object(cmp, "list_releases", side_effect=cmp.CompareError("gh is not signed in")):
            code, _ = self.run_main("--candidate-file", str(self.good))
        self.assertEqual(code, 0)
        self.assertIn("gh is not signed in", self.written()["gates"][0]["note"])

    def test_listing_releases_shows_which_one_is_live(self):
        self.releases = [{"tagName": "fuel_moisture-v1", "isPrerelease": True, "publishedAt": "2026-08-01T00:00:00Z"},
                         {"tagName": "fuel_moisture-v2", "isPrerelease": False, "publishedAt": "2026-08-16T00:00:00Z"}]
        code, output = self.run_main("--list-releases")
        self.assertEqual(code, 0)
        self.assertIn("Marked live on GitHub: fuel_moisture-v2", output)
        self.releases = [{"tagName": "fuel_moisture-v1", "isPrerelease": True, "publishedAt": "2026-08-01T00:00:00Z"}]
        self.assertIn("No release is marked live", self.run_main("--list-releases")[1])

    def test_env_variable_names_the_live_model(self):
        with patch.dict(os.environ, {"SMF_FUEL_INCUMBENT": str(self.weak)}):
            code, _ = self.run_main("--candidate-file", str(self.good))
        self.assertEqual(code, 0)
        self.assertIsNotNone(self.written()["overall_pass"])


if __name__ == "__main__":
    unittest.main()
