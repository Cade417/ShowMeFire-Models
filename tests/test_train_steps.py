import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import paths
from pipeline import registry, train_steps
from pipeline.registry import TrainStep, TrainTarget


class _PyStep(TrainStep):
    """A step that runs an inline `python -c` snippet, so tests need no real scripts."""
    def __init__(self, label, code, args):
        super().__init__(label=label, args=args)
        self.code = code

    def available(self):
        return True

    def build_command(self, args=None):
        return [sys.executable, "-c", self.code, *(self.args if args is None else args)]


def _run(model_type, **kwargs):
    out = StringIO()
    with redirect_stdout(out):
        code = train_steps.run_steps(model_type, **kwargs)
    return code, out.getvalue()


class TrainStepsTests(unittest.TestCase):
    def _register(self, steps):
        target = TrainTarget(model_type="fake_family", label="Fake family", steps=steps)
        patcher = patch.dict(train_steps.TRAIN_TARGETS_BY_TYPE, {"fake_family": target})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_runs_steps_in_order_and_reports_success(self):
        log = Path(tempfile.mkdtemp()) / "order.txt"
        code_for = lambda tag: f"open(r'{log}', 'a').write('{tag}')"
        self._register([_PyStep("one", code_for("1"), []), _PyStep("two", code_for("2"), [])])
        code, output = _run("fake_family")
        self.assertEqual(code, 0)
        self.assertEqual(log.read_text(), "12")
        self.assertIn("all steps complete", output)

    def test_stops_at_first_failure_and_names_the_resume_step(self):
        log = Path(tempfile.mkdtemp()) / "order.txt"
        self._register([_PyStep("one", f"open(r'{log}', 'a').write('1')", []),
                        _PyStep("boom", "raise SystemExit(3)", []),
                        _PyStep("three", f"open(r'{log}', 'a').write('3')", [])])
        code, output = _run("fake_family")
        self.assertEqual(code, 3)
        self.assertEqual(log.read_text(), "1")
        self.assertIn("--from-step 2", output)

    def test_from_step_skips_earlier_steps(self):
        log = Path(tempfile.mkdtemp()) / "order.txt"
        self._register([_PyStep("one", f"open(r'{log}', 'a').write('1')", []),
                        _PyStep("two", f"open(r'{log}', 'a').write('2')", [])])
        self.assertEqual(_run("fake_family", from_step=2)[0], 0)
        self.assertEqual(log.read_text(), "2")

    def test_list_only_runs_nothing(self):
        log = Path(tempfile.mkdtemp()) / "order.txt"
        self._register([_PyStep("one", f"open(r'{log}', 'a').write('1')", [])])
        code, output = _run("fake_family", list_only=True)
        self.assertEqual(code, 0)
        self.assertFalse(log.exists())
        self.assertIn("1. one", output)

    def test_missing_env_placeholder_blocks_before_any_step_runs(self):
        log = Path(tempfile.mkdtemp()) / "order.txt"
        self._register([_PyStep("first", f"open(r'{log}', 'a').write('x')", []),
                        _PyStep("needs env", "pass", ["--v", "{env:SMF_TEST_NEVER_SET}"])])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SMF_TEST_NEVER_SET", None)
            code, output = _run("fake_family")
        self.assertEqual(code, 2)
        self.assertIn("SMF_TEST_NEVER_SET", output)
        self.assertFalse(log.exists())

    def test_env_placeholder_is_substituted(self):
        with patch.dict(os.environ, {"SMF_TEST_VALUE": " abc "}):
            self.assertEqual(train_steps.resolve_args(["--v", "{env:SMF_TEST_VALUE}"]), ["--v", "abc"])

    def test_latest_placeholder_picks_newest_file_and_errors_when_none(self):
        with tempfile.TemporaryDirectory() as root:
            data_root = Path(root)
            (data_root / "models").mkdir()
            old, new = data_root / "models" / "a_1.pt", data_root / "models" / "a_2.pt"
            old.write_bytes(b"o")
            new.write_bytes(b"n")
            os.utime(old, (time.time() - 100, time.time() - 100))
            with patch.object(paths, "DATA_ROOT", data_root), redirect_stdout(StringIO()):
                self.assertEqual(train_steps.resolve_args(["--c", "{latest:models/a_*.pt}"]), ["--c", str(new)])
                with self.assertRaises(train_steps.StepInputError):
                    train_steps.resolve_args(["{latest:models/none_*.pt}"])

    def test_unknown_model_type_is_a_clean_error(self):
        code, output = _run("definitely_not_a_family")
        self.assertEqual(code, 2)
        self.assertIn("no multi-step training chain", output)


class RegisteredTargetsTests(unittest.TestCase):
    def test_every_multi_step_target_uses_a_known_model_type(self):
        from models.model_types import KNOWN_MODEL_TYPES
        for target in registry.TRAIN_TARGETS:
            if target.steps:
                self.assertIn(target.model_type, KNOWN_MODEL_TYPES, target.model_type)

    def test_registered_step_scripts_exist_except_documented_gap(self):
        # fire_behavior_static's register script ships with the PR branch; allow exactly that gap.
        for target in registry.TRAIN_TARGETS:
            for step in target.steps:
                if step.script and not step.script.exists():
                    self.assertEqual(step.script.name, "register_fire_behavior_static.py", f"{target.model_type}: {step.script}")

    def test_multi_step_target_builds_a_single_runner_command(self):
        target = registry.TRAIN_TARGETS_BY_TYPE["fuel_moisture_station_hybrid"]
        self.assertEqual(target.build_command(), [sys.executable, "-m", "pipeline.train_steps", "fuel_moisture_station_hybrid"])

    def test_fuel_moisture_spatial_is_not_registered_one_click(self):
        self.assertNotIn("fuel_moisture_spatial", registry.TRAIN_TARGETS_BY_TYPE)


if __name__ == "__main__":
    unittest.main()
