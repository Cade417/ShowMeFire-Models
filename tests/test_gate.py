"""The data ledger is written from real files, and the training gate blocks/warns from it."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from pipeline import gate, health

TODAY = date(2026, 11, 18)


def touch(root, rel, name):
    path = Path(root) / rel
    path.mkdir(parents=True, exist_ok=True)
    (path / name).write_bytes(b"x")


def fill(root, days_back, skip=()):
    for n in range(days_back):
        d = TODAY - timedelta(days=n)
        if d in skip:
            continue
        stamp = d.strftime("%Y%m%d")
        touch(root, "archive/raw_data", f"obs_{stamp}.json")
        touch(root, "cache/hrrr", f"hrrr_{stamp}_12z_f04-15.nc")
        touch(root, "cache/rtma", f"rtma_{stamp}_19z.nc")


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_the_ledger_is_written_from_real_files_and_can_be_read_back(self):
        fill(self.root, 5)
        health.build(root=self.root, today=TODAY, save_ledger=True)
        ledger = health.read_ledger(self.root)
        self.assertEqual(ledger["datasets"]["hrrr"]["last"], "2026-11-18")
        self.assertEqual(len(ledger["datasets"]["hrrr"]["days"]), 5)
        self.assertEqual(ledger["datasets"]["hrrr"]["days"]["2026-11-18"], 1)

    def test_a_plain_scan_writes_nothing(self):
        fill(self.root, 3)
        health.build(root=self.root, today=TODAY)
        self.assertIsNone(health.read_ledger(self.root))

    def test_the_ledger_file_does_not_count_as_data(self):
        fill(self.root, 3)
        health.build(root=self.root, today=TODAY, save_ledger=True)
        again = health.build(root=self.root, today=TODAY, with_ledger=True)
        self.assertEqual(again["ledger"]["datasets"]["observations"]["files"], 3)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def check(self, model="fuel_moisture"):
        return gate.check(model, root=self.root, today=TODAY)

    def test_current_data_passes(self):
        fill(self.root, 40)
        result = self.check()
        self.assertTrue(result["ok"])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["used"]["hrrr"]["days"], 40)

    def test_a_missing_dataset_blocks(self):
        fill(self.root, 40)
        for f in (self.root / "cache" / "rtma").glob("*"):
            f.unlink()
        result = self.check()
        self.assertFalse(result["ok"])
        self.assertTrue(any(b.startswith("rtma:") for b in result["blocks"]))

    def test_stale_data_blocks(self):
        for n in range(40):
            d = TODAY - timedelta(days=20 + n)
            stamp = d.strftime("%Y%m%d")
            touch(self.root, "archive/raw_data", f"obs_{stamp}.json")
            touch(self.root, "cache/hrrr", f"hrrr_{stamp}_12z_f04-15.nc")
            touch(self.root, "cache/rtma", f"rtma_{stamp}_19z.nc")
        result = self.check()
        self.assertFalse(result["ok"])
        self.assertIn("days old", result["blocks"][0])

    def test_a_recent_hole_warns_but_does_not_block(self):
        hole = {TODAY - timedelta(days=n) for n in (6, 7, 8, 9)}
        fill(self.root, 40, skip=hole)
        result = self.check()
        self.assertTrue(result["ok"])
        self.assertTrue(any("4 days" in w for w in result["warnings"]))

    def test_ignored_hrrr_files_warn(self):
        fill(self.root, 40)
        touch(self.root, "cache/hrrr", "hrrr_20261110_09z_f05-18.nc")
        self.assertTrue(any("ignores" in w for w in self.check()["warnings"]))

    def test_an_ungated_family_passes_untouched(self):
        self.assertEqual(self.check("fire_outlook"), {"gated": False, "ok": True, "blocks": [], "warnings": [], "used": {}})


class EnforceTests(unittest.TestCase):
    def run_enforce(self, result, stages, **kw):
        lines = []
        with patch.object(gate, "check", return_value=result):
            ok = gate.enforce("fuel_moisture", stages, say=lines.append, **kw)
        return ok, "\n".join(lines)

    BAD = {"gated": True, "ok": False, "blocks": ["rtma: no dated files"], "warnings": [], "used": {}}
    GOOD = {"gated": True, "ok": True, "blocks": [], "warnings": ["hrrr: hole"], "used": {"hrrr": {"first": "a", "last": "b", "days": 3}}}

    def test_blocked_data_stops_a_training_stage(self):
        ok, text = self.run_enforce(self.BAD, {"train"})
        self.assertFalse(ok)
        self.assertIn("BLOCKED", text)
        self.assertIn("--skip-gate", text)

    def test_evaluate_only_is_never_gated(self):
        with patch.object(gate, "check", side_effect=AssertionError("must not scan")):
            self.assertTrue(gate.enforce("fuel_moisture", {"evaluate"}, say=lambda *_: None))

    def test_skip_is_allowed_but_said_out_loud(self):
        ok, text = self.run_enforce(self.BAD, {"train"}, skip=True)
        self.assertTrue(ok)
        self.assertIn("SKIPPED", text)

    def test_passing_prints_warnings_and_the_inputs_used(self):
        ok, text = self.run_enforce(self.GOOD, {"data", "train"})
        self.assertTrue(ok)
        self.assertIn("gate warning: hrrr: hole", text)
        self.assertIn("Data gate passed", text)


if __name__ == "__main__":
    unittest.main()
