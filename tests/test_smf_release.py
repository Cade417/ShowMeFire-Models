"""`smf release`: a candidate needs evidence for THIS exact model, and --dry-run publishes nothing."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import paths
from models import versioning
from pipelines import publish_release
from pipeline.registry import TRAIN_TARGETS_BY_TYPE
from smf import release as smf_release


def args(**extra):
    base = dict(model="fuel_moisture", version=None, repo="o/r", out=None, archive_only=False, rebuild=False, allow_failed=False, dry_run=False)
    base.update(extra)
    return SimpleNamespace(**base)


class ReleaseGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.reports = root / "reports"
        self.reports.mkdir()
        model = root / "m.json"
        model.write_bytes(b"CANDIDATE")
        for patcher in (patch.multiple(versioning, API_DIR=root, MODELS_DIR=root / "models", CONFIG_PATH=root / "models" / "config.json",
                                       VERSIONS_DIR=root / "models" / "versions"), patch.object(paths, "REPORTS_DIR", self.reports)):
            patcher.start()
            self.addCleanup(patcher.stop)
        versioning.register_trained_model("fuel_moisture", source_path=model, performance={"mae": 2.4})
        self.sha = versioning.get_model_entry("fuel_moisture")["beta"]["sha256"]
        self.target = TRAIN_TARGETS_BY_TYPE["fuel_moisture"]
        self.calls = []

    def write_report(self, sha, passed=True):
        (self.reports / "fuel_moisture_head_to_head.json").write_text(json.dumps({
            "generated_at": "2026-11-18T22:00:00Z", "overall_pass": passed, "failed_gates": [] if passed else ["mae_5pct_better"],
            "scores": {"candidate": 2.4, "live_model": 2.5}, "plain_summary": "x", "candidate": {"sha256": sha}, "live_model": {}, "gates": []}))

    def run_release(self, **extra):
        def fake_publish(model_type, version=None, repo=None, run=None, dry_run=False):
            self.calls.append(("publish", dry_run))
            return {"tag": "fuel_moisture-2026.11.18-aaaa", "identity": "i", "assets": ["m.json"], "dry_run": dry_run}
        with patch.object(publish_release, "publish", fake_publish), contextlib.redirect_stdout(io.StringIO()) as out:
            code = smf_release.release(self.target, args(**extra))
        return code, out.getvalue()

    def test_no_report_for_this_model_blocks_the_release(self):
        code, output = self.run_release()
        self.assertEqual(code, 1)
        self.assertIn("no head-to-head report for this exact model", output)
        self.assertEqual(self.calls, [])

    def test_a_report_for_a_different_candidate_is_not_evidence(self):
        self.write_report("f" * 64)
        code, output = self.run_release()
        self.assertEqual(code, 1)
        self.assertIn("different candidate", output)
        self.assertEqual(self.calls, [])

    def test_the_matching_report_lets_it_through_and_says_what_to_do_next(self):
        self.write_report(self.sha)
        code, output = self.run_release()
        self.assertEqual(code, 0)
        self.assertEqual(self.calls, [("publish", False)])
        self.assertIn("fuel_moisture-2026.11.18-aaaa", output)
        self.assertIn("Import from GitHub Release", output)

    def test_a_failed_head_to_head_still_blocks_even_with_matching_evidence(self):
        self.write_report(self.sha, passed=False)
        with patch.object(smf_release.report, "summarize", return_value={"overall_pass": False}),                 patch.object(smf_release.report, "print_one"):
            code, output = self.run_release()
        self.assertEqual(code, 1)
        self.assertEqual(self.calls, [])

    def test_allow_failed_is_the_explicit_override(self):
        code, _ = self.run_release(allow_failed=True)
        self.assertEqual(code, 0)
        self.assertEqual(self.calls, [("publish", False)])

    def test_dry_run_is_passed_through_so_nothing_is_published(self):
        self.write_report(self.sha)
        code, _ = self.run_release(dry_run=True)
        self.assertEqual(code, 0)
        self.assertEqual(self.calls, [("publish", True)])


class DryRunPublishTests(unittest.TestCase):
    def test_a_dry_run_makes_no_github_calls_and_shows_the_identity_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "fuel_moisture_0.0.1-beta.2.json"
            model.write_bytes(b"X")
            beta = {"version": "0.0.1-beta.2", "identity": "fuel_moisture@2026.11.18-7dd24676", "sha256": "7dd24676" + "0" * 56,
                    "performance": {}, "metadata": {}}

            def never(*a, **k):
                raise AssertionError("a dry run must not call gh")
            with patch.object(publish_release, "get_model_entry", return_value={"beta": beta}), \
                    patch.object(publish_release, "load_active_model_path", return_value=model), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                result = publish_release.publish("fuel_moisture", repo="o/r", run=never, dry_run=True)
            self.assertTrue(result["dry_run"])
            self.assertEqual(result["tag"], "fuel_moisture-2026.11.18-7dd24676")
            self.assertIn("DRY RUN", out.getvalue())


if __name__ == "__main__":
    unittest.main()
