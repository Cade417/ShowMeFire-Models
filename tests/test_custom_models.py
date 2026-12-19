"""Models made with `smf new-model`: scaffold, registry entry, and the build/train/evaluate/register chain.

Everything runs in a temp folder: the package dir, targets.json and the data root are all patched, so the real
custom_models/ and the real SMF_DATA_ROOT are never touched.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import paths
from custom_models import runtime, targets
from pipeline.registry import TrainStep, TrainTarget


def _table(rows=600, leak=False, classification=False, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=rows, freq="D").astype(str),
                          "temp": rng.normal(20, 8, rows), "rh": rng.uniform(10, 90, rows)})
    signal = 0.4 * frame.temp - 0.1 * frame.rh
    if classification:
        frame["target"] = (signal + rng.normal(0, 2, rows) > signal.median()).astype(int)
    else:
        frame["target"] = signal + rng.normal(0, 1, rows)
    if leak:
        frame["copy_of_target"] = frame["target"]
    return frame


class CustomModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.package = base / "custom_models"
        self.package.mkdir()
        self.root = base / "data"
        self.root.mkdir()
        for patcher in (patch.object(runtime, "PACKAGE_DIR", self.package), patch.object(targets, "PACKAGE_DIR", self.package),
                        patch.object(targets, "TARGETS_FILE", self.package / "targets.json"), patch.object(paths, "DATA_ROOT", self.root)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def make(self, name="grass_risk", **kwargs):
        return targets.create(name, **kwargs)

    def put_table(self, name, frame):
        frame.to_csv(self.root / "custom" / name / "dataset.csv", index=False)

    def run_chain(self, name):
        codes = {}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            for step in ("build", "train", "evaluate", "register"):
                codes[step] = runtime.run_step(step, name)
                if codes[step]:
                    break
        return codes, out.getvalue()

    # --- scaffold ---

    def test_names_are_validated(self):
        for bad in ("Bad Name", "ab", "1abc", "has-dash", "x" * 60, ""):
            with self.assertRaises(ValueError, msg=bad):
                self.make(bad)
        with self.assertRaises(ValueError):
            self.make("fire_escape")                       # a built-in
        with self.assertRaises(ValueError):
            self.make("runtime")                           # would shadow the engine
        self.make("grass_risk")
        with self.assertRaises(ValueError):
            self.make("grass_risk")                        # duplicate

    def test_create_writes_folder_config_and_registry_entry(self):
        made = self.make("grass_risk", label="Grass risk", kind="classification", target="burned")
        folder = Path(made["folder"])
        for name in ("__init__.py", "build.py", "train.py", "evaluate.py", "register.py", "config.json", "README.md"):
            self.assertTrue((folder / name).is_file(), name)
        config = json.loads((folder / "config.json").read_text())
        self.assertEqual((config["kind"], config["target"]), ("classification", "burned"))
        self.assertEqual([e["model_type"] for e in targets.load_entries()], ["grass_risk"])
        built = targets.build_targets(TrainTarget, TrainStep, paths)
        self.assertEqual(len(built), 1)
        target = built[0]
        self.assertTrue(target.custom)
        self.assertEqual([s.stage for s in target.steps], ["build", "train", "evaluate", "register"])
        self.assertEqual(target.report_path, self.root / "custom" / "grass_risk" / "report.json")
        self.assertEqual(target.report_adapter, "gates")

    def test_entry_without_its_folder_is_ignored(self):
        self.make("grass_risk")
        import shutil
        shutil.rmtree(self.package / "grass_risk")
        self.assertEqual(targets.load_entries(), [])

    # --- the chain ---

    def test_full_chain_passes_on_real_signal(self):
        self.make("grass_risk")
        self.put_table("grass_risk", _table())
        codes, _ = self.run_chain("grass_risk")
        self.assertEqual(codes, {"build": 0, "train": 0, "evaluate": 0, "register": 0})
        report = json.loads((self.root / "custom" / "grass_risk" / "report.json").read_text())
        self.assertTrue(report["overall_pass"])
        self.assertLess(report["scores"]["candidate"], report["scores"]["guess_the_average"])
        meta = json.loads((self.root / "custom" / "grass_risk" / "candidate" / "metadata.json").read_text())
        self.assertTrue(meta["ready"])

    def test_scorecard_adapter_understands_the_report(self):
        from smf import report
        self.make("grass_risk")
        self.put_table("grass_risk", _table())
        self.run_chain("grass_risk")
        target = targets.build_targets(TrainTarget, TrainStep, paths)[0]
        summary = report.summarize(target)
        self.assertIs(summary["overall_pass"], True)
        self.assertTrue(report.beats_baseline(summary["headline"]))
        self.assertEqual(len(summary["gates"]), 5)

    def test_classification_reports_auc(self):
        self.make("grass_risk", kind="classification")
        self.put_table("grass_risk", _table(classification=True))
        codes, _ = self.run_chain("grass_risk")
        self.assertEqual(codes["evaluate"], 0)
        report = json.loads((self.root / "custom" / "grass_risk" / "report.json").read_text())
        self.assertIn("auc", report["metrics"])

    def test_leaky_feature_fails_the_evaluation_and_blocks_registration(self):
        self.make("grass_risk")
        self.put_table("grass_risk", _table(leak=True))
        codes, output = self.run_chain("grass_risk")
        self.assertEqual(codes["evaluate"], 1)
        self.assertIn("copy_of_target", output)
        report = json.loads((self.root / "custom" / "grass_risk" / "report.json").read_text())
        self.assertFalse(report["overall_pass"])
        self.assertIn("no_feature_gives_away_the_answer", report["failed_gates"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runtime.run_step("register", "grass_risk"), 1)
        meta = json.loads((self.root / "custom" / "grass_risk" / "candidate" / "metadata.json").read_text())
        self.assertFalse(meta["ready"])

    def test_no_signal_does_not_pass(self):
        self.make("grass_risk")
        frame = _table()
        frame["target"] = np.random.default_rng(5).normal(0, 1, len(frame))     # pure noise
        self.put_table("grass_risk", frame)
        codes, _ = self.run_chain("grass_risk")
        self.assertEqual(codes["evaluate"], 1)

    def test_too_few_rows_fails(self):
        self.make("grass_risk")
        self.put_table("grass_risk", _table(rows=120))
        codes, _ = self.run_chain("grass_risk")
        self.assertEqual(codes["evaluate"], 1)
        report = json.loads((self.root / "custom" / "grass_risk" / "report.json").read_text())
        self.assertIn("enough_training_rows", report["failed_gates"])

    # --- problems the user can fix get a plain message, not a traceback ---

    def test_missing_table_is_a_plain_message(self):
        self.make("grass_risk")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = runtime.run_step("build", "grass_risk")
        self.assertEqual(code, 2)
        self.assertIn("dataset.csv", out.getvalue())

    def test_missing_target_column_and_bad_dates(self):
        self.make("grass_risk")
        frame = _table().rename(columns={"target": "something_else"})
        self.put_table("grass_risk", frame)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(runtime.run_step("build", "grass_risk"), 2)
        self.assertIn("no 'target' column", out.getvalue())
        frame = _table()
        frame.loc[3, "date"] = "not a date"
        self.put_table("grass_risk", frame)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(runtime.run_step("build", "grass_risk"), 2)
        self.assertIn("not a date", out.getvalue())

    def test_classification_target_must_be_zero_or_one(self):
        self.make("grass_risk", kind="classification")
        self.put_table("grass_risk", _table())            # continuous target
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(runtime.run_step("build", "grass_risk"), 2)
        self.assertIn("0 and 1", out.getvalue())

    def test_train_before_build_says_what_to_do(self):
        self.make("grass_risk")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(runtime.run_step("train", "grass_risk"), 2)
        self.assertIn("build step first", out.getvalue())

    # --- the split is honest ---

    def test_time_split_never_cuts_a_date_in_half_and_tests_on_the_newest(self):
        frame = pd.DataFrame({"date": ["2025-01-01"] * 10 + ["2025-01-02"] * 10 + ["2025-01-03"] * 10 + ["2025-01-04"] * 10, "x": range(40)})
        train, test, note = runtime.split_by_time(frame.sample(frac=1, random_state=1), "date", 0.3)
        self.assertTrue(set(train.date).isdisjoint(set(test.date)))
        self.assertLess(pd.to_datetime(train.date).max(), pd.to_datetime(test.date).min())
        self.assertIn("by time", note)

    def test_no_date_column_is_flagged_not_silently_accepted(self):
        _, _, note = runtime.split_by_time(pd.DataFrame({"x": range(50)}), "", 0.2)
        self.assertIn("no date column", note)
        self.make("grass_risk", date_column="")
        self.put_table("grass_risk", _table().drop(columns=["date"]))
        self.run_chain("grass_risk")
        report = json.loads((self.root / "custom" / "grass_risk" / "report.json").read_text())
        gate = next(g for g in report["gates"] if g["name"] == "test_data_is_newer_than_training_data")
        self.assertEqual(gate["status"], "deferred")


if __name__ == "__main__":
    unittest.main()
