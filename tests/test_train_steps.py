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

    def _staged(self):
        log = Path(tempfile.mkdtemp()) / "order.txt"
        step = lambda tag, stage: _PyStep(tag, f"open(r'{log}', 'a').write('{tag}')", [])
        steps = [step("b", "build"), step("t", "train"), step("u", "train"), step("e", "evaluate")]
        for item, stage in zip(steps, ("build", "train", "train", "evaluate")):
            item.stage = stage
        self._register(steps)
        return log

    def test_stage_runs_only_that_stages_steps(self):
        log = self._staged()
        code, output = _run("fake_family", stage="train")
        self.assertEqual((code, log.read_text()), (0, "tu"))
        self.assertIn("train stage complete", output)

    def test_from_stage_runs_from_its_first_step_to_the_end(self):
        log = self._staged()
        self.assertEqual(_run("fake_family", from_stage="train")[0], 0)
        self.assertEqual(log.read_text(), "tue")

    def test_a_stage_the_chain_does_not_have_is_a_clean_error(self):
        log = self._staged()
        code, output = _run("fake_family", stage="register")
        self.assertEqual(code, 2)
        self.assertFalse(log.exists())
        self.assertIn("has no 'register' stage", output)

    def test_unknown_model_type_is_a_clean_error(self):
        code, output = _run("definitely_not_a_family")
        self.assertEqual(code, 2)
        self.assertIn("no multi-step training chain", output)


class RegisteredTargetsTests(unittest.TestCase):
    def test_every_multi_step_target_that_registers_uses_a_known_model_type(self):
        # A chain that ends in the model registry must use a type the registry (and publish_release) knows.
        # fire_escape is the one chain that never registers: it ships its own release archive.
        from models.model_types import KNOWN_MODEL_TYPES
        for target in registry.TRAIN_TARGETS:
            if target.steps and target.release != "archive":
                self.assertIn(target.model_type, KNOWN_MODEL_TYPES, target.model_type)

    def test_every_step_has_a_known_stage_and_stages_only_move_forward(self):
        for target in registry.TRAIN_TARGETS:
            order = [registry.STAGES.index(step.stage) for step in target.steps]
            self.assertEqual(order, sorted(order), target.model_type)

    def test_every_module_step_and_module_target_can_be_found(self):
        # A target pointing at something with no entry point exits 0 having done nothing (fire_risk_fusion did).
        import importlib.util
        for target in registry.TRAIN_TARGETS:
            modules = [step.module for step in target.steps if step.module] + ([target.module] if target.module else [])
            for module in modules:
                spec = importlib.util.find_spec(module)
                self.assertIsNotNone(spec, f"{target.model_type}: {module}")
                self.assertIn('__name__ == "__main__"', Path(spec.origin).read_text(encoding="utf-8"),
                              f"{target.model_type}: {module} has no entry point")

    def test_every_script_target_does_something_when_run(self):
        # Either a `__main__` guard, or statements at the top level beyond imports, definitions and constants.
        import ast
        passive = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)
        for target in registry.TRAIN_TARGETS:
            scripts = [step.script for step in target.steps if step.script] + ([target.script] if target.script else [])
            for script in scripts:
                if not script.exists():
                    continue
                source = script.read_text(encoding="utf-8")
                body = ast.parse(source).body
                acts = any(not isinstance(node, passive) and not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
                           for node in body)
                self.assertTrue(acts, f"{target.model_type}: {script.name} defines things but runs nothing")

    def test_the_three_repaired_targets_run_their_whole_chain(self):
        stages = lambda key: [step.stage for step in registry.TRAIN_TARGETS_BY_TYPE[key].steps]
        self.assertEqual(stages("fire_risk_fusion"), ["train", "evaluate", "register"])
        self.assertEqual(stages("fire_weather_ml"), ["build", "train", "evaluate", "register"])
        self.assertEqual(stages("fire_weather_index"), ["build", "evaluate", "register"])
        self.assertEqual(registry.TRAIN_TARGETS_BY_TYPE["fire_escape"].release, "archive")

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
