"""Provenance recorded with a model, the identity stamped at registration, and the evidence attached at publish."""
import hashlib
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import paths
from core import provenance
from models import identity, versioning
from pipelines import publish_release


class ProvenanceTests(unittest.TestCase):
    def test_collect_fingerprints_the_training_table_and_never_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            table = Path(tmp) / "final_training_data.csv"
            table.write_bytes(b"a,b\n1,2\n")
            record = provenance.collect(training_table=table, rows=1, first_time=datetime(2026, 1, 1), last_time=datetime(2026, 1, 2),
                                        days_used=2, params={"max_depth": 5})
            self.assertEqual(record["inputs"]["training_table"]["sha256"], hashlib.sha256(b"a,b\n1,2\n").hexdigest())
            self.assertEqual(record["inputs"]["days_used"], 2)
            self.assertEqual(record["params"], {"max_depth": 5})
            self.assertEqual(record["schema"], "smf-provenance-1")
            json.dumps(record)                                                 # must be storable in the registry as-is
            missing = provenance.collect(training_table=Path(tmp) / "nope.csv")
            self.assertIsNone(missing["inputs"]["training_table"]["sha256"])
            self.assertIn("not found", missing["inputs"]["training_table"]["note"])

    def test_outside_a_git_checkout_the_commit_is_null_with_a_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = provenance.code_version(Path(tmp))
            self.assertIsNone(record["git_commit"])
            self.assertTrue(record["note"])


class RegistrationIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        patcher = patch.multiple(versioning, API_DIR=root, MODELS_DIR=root / "models", CONFIG_PATH=root / "models" / "config.json",
                                 VERSIONS_DIR=root / "models" / "versions")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.root = root

    def test_a_registered_model_gets_the_identity_of_its_checksum(self):
        model = self.root / "m.json"
        model.write_bytes(b"MODEL BYTES")
        versioning.register_trained_model("fuel_moisture", source_path=model, performance={"mae": 2.4})
        record = versioning.get_model_entry("fuel_moisture")["beta"]
        self.assertEqual(record["sha256"], hashlib.sha256(b"MODEL BYTES").hexdigest())
        self.assertTrue(identity.IDENTITY_RE.match(record["identity"]))
        self.assertTrue(record["identity"].endswith(record["sha256"][:8]))

    def test_the_same_bytes_registered_twice_have_the_same_checksum_part_whatever_the_counter_says(self):
        model = self.root / "m.json"
        model.write_bytes(b"MODEL BYTES")
        versioning.register_trained_model("fuel_moisture", source_path=model)
        first = versioning.get_model_entry("fuel_moisture")["beta"]
        versioning.register_trained_model("fuel_moisture", source_path=model)
        second = versioning.get_model_entry("fuel_moisture")["beta"]
        self.assertNotEqual(first["version"], second["version"])              # the per-machine counter moves...
        self.assertTrue(identity.same_model(first["identity"], second["identity"]))  # ...the identity does not

    def test_a_bundle_gets_a_bundle_identity(self):
        a, b = self.root / "a.json", self.root / "b.json"
        a.write_text("{}"); b.write_text("[]")
        versioning.register_trained_model("fire_weather_index", assets={"factor_weights": str(a), "category_thresholds": str(b)})
        record = versioning.get_model_entry("fire_weather_index")["beta"]
        self.assertTrue(record["identity"].startswith("fire_weather_index@"))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.object(paths, "REPORTS_DIR", Path(self.tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_report(self, sha):
        (Path(self.tmp.name) / "fuel_moisture_head_to_head.json").write_text(json.dumps({
            "generated_at": "2026-11-18T22:00:00Z", "overall_pass": False, "failed_gates": ["mae_5pct_better"],
            "scores": {"candidate": 2.42, "live_model": 2.51}, "plain_summary": "3.8% better", "row_count": 20348,
            "candidate": {"sha256": sha}, "live_model": {"label": "x"}, "gates": [], "secret_extra": "dropped"}))

    def test_the_report_for_this_exact_model_is_attached(self):
        self.write_report("a" * 64)
        evidence = publish_release.head_to_head_evidence("fuel_moisture", "a" * 64)
        self.assertEqual(evidence["head_to_head"]["scores"]["candidate"], 2.42)
        self.assertNotIn("secret_extra", evidence["head_to_head"])

    def test_a_report_written_for_another_candidate_is_never_attached(self):
        self.write_report("a" * 64)
        self.assertIsNone(publish_release.head_to_head_evidence("fuel_moisture", "b" * 64))
        self.assertIsNone(publish_release.head_to_head_evidence("fuel_moisture", None))
        self.assertIsNone(publish_release.head_to_head_evidence("fire_escape", "a" * 64))


if __name__ == "__main__":
    unittest.main()
