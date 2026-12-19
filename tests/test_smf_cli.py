"""The smf front door: what it lists, what it launches, and the mirror check."""
import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pipeline import registry
from smf import cli, mirrors


def run_cli(*argv):
    out = StringIO()
    with redirect_stdout(out):
        code = cli.main(list(argv))
    return code, out.getvalue()


class ListAndRunTests(unittest.TestCase):
    def setUp(self):
        # Every job these tests start is recorded in a throwaway folder, never the real one.
        from pipeline import jobs
        patcher = patch.object(jobs, "JOBS_DIR", Path(tempfile.mkdtemp()))
        self.jobs_dir = patcher.start()
        self.addCleanup(patcher.stop)

    def _fake(self, **kwargs):
        """A registered model whose whole job is `python -m platform` (a real module with an entry point)."""
        target = registry.TrainTarget(model_type="fake_model", label="Fake model", module="platform", **kwargs)
        patcher = patch.dict(registry.TRAIN_TARGETS_BY_TYPE, {"fake_model": target})
        patcher.start()
        self.addCleanup(patcher.stop)
        return target

    def _started_command(self, *argv):
        """Run the CLI with job launching stubbed out; returns (exit code, the command it would have launched, kwargs)."""
        from pipeline import jobs
        job = SimpleNamespace(id="abc", log_path=self.jobs_dir / "abc.log")
        with patch.object(jobs.JobManager, "start", return_value=job) as start, patch.object(cli, "follow", return_value=0):
            code, _output = run_cli(*argv)
        return code, start.call_args.args[1], start.call_args.kwargs

    def test_list_names_every_registered_model(self):
        code, output = run_cli("list")
        self.assertEqual(code, 0)
        for target in registry.TRAIN_TARGETS:
            self.assertIn(target.model_type, output)
        self.assertIn("data > build > train > evaluate > register", output)       # fire_escape

    def test_run_list_prints_the_chain_without_starting_a_job(self):
        with patch.object(cli.subprocess, "call", return_value=0) as call:
            code, _output = run_cli("run", "fire_weather_ml", "--list")
        self.assertEqual(code, 0)
        self.assertEqual(call.call_args.args[0][-2:], ["fire_weather_ml", "--list"])
        self.assertEqual(list(self.jobs_dir.glob("*.json")), [])

    def test_run_passes_stage_selection_to_the_step_runner(self):
        code, command, kwargs = self._started_command("run", "fire_escape", "--from-stage", "evaluate")
        self.assertEqual(code, 0)
        self.assertEqual(command[1:], ["-m", "pipeline.train_steps", "fire_escape", "--from-stage", "evaluate"])
        self.assertEqual(command[0], sys.executable)                   # the Python smf itself runs under
        self.assertEqual(kwargs, {"kind": "run", "target": "fire_escape", "lock_group": "model:fire_escape"})

    def test_run_one_script_model_launches_that_script(self):
        code, command, _kwargs = self._started_command("run", "fire_outlook")
        self.assertEqual((code, command[1:]), (0, ["-m", "fire_outlook.retrain"]))

    def test_run_is_a_recorded_job_whose_output_is_shown(self):
        from pipeline.jobs import JobManager
        self._fake()
        code, output = run_cli("run", "fake_model")
        self.assertEqual(code, 0)
        recorded = JobManager().list()
        self.assertEqual([(job.status, job.kind, job.target) for job in recorded], [("ok", "run", "fake_model")])
        self.assertIn(recorded[0].id, output)
        self.assertIn(recorded[0].tail().strip(), output)              # the job's own output reached the terminal

    def test_a_failing_run_returns_its_exit_code_and_names_the_log(self):
        target = self._fake()
        target.module, target.script = None, None
        with patch.object(registry.TrainTarget, "build_command", return_value=[sys.executable, "-c", "raise SystemExit(4)"]), \
                patch.object(registry.TrainTarget, "available", return_value=True):
            code, output = run_cli("run", "fake_model")
        self.assertEqual(code, 4)
        self.assertIn("[failed]", output)

    def test_a_second_run_of_the_same_model_is_refused(self):
        from pipeline.jobs import JobManager
        self._fake()
        holder = JobManager().start("already going", [sys.executable, "-c", "import time; time.sleep(60)"], self.jobs_dir,
                                    lock_group="model:fake_model")
        self.addCleanup(lambda: JobManager().cancel(holder.id))
        code, output = run_cli("run", "fake_model")
        self.assertEqual(code, 3)
        self.assertIn(f"smf cancel {holder.id}", output)
        code, output = run_cli("cancel", holder.id)
        self.assertEqual(code, 0)
        self.assertIn("cancelled", output)
        self.assertIn("cancelled", run_cli("jobs")[1])

    def test_stage_options_on_a_one_script_model_are_refused_not_ignored(self):
        from pipeline import jobs
        with patch.object(jobs.JobManager, "start") as start:
            code, output = run_cli("run", "fire_outlook", "--stage", "train")
        self.assertEqual(code, 2)
        start.assert_not_called()
        self.assertIn("no separate stages", output)

    def test_unknown_model_is_a_clean_error(self):
        code, output = run_cli("run", "definitely_not_a_model")
        self.assertEqual(code, 2)
        self.assertIn("smf list", output)
        self.assertEqual(run_cli("cancel", "nope")[0], 2)
        self.assertEqual(run_cli("report", "definitely_not_a_model")[0], 2)

    def test_a_non_trainable_entry_is_refused_with_its_note(self):
        from pipeline import jobs
        self._fake(trainable=False, note="frozen on purpose")
        with patch.object(jobs.JobManager, "start") as start:
            code, output = run_cli("run", "fake_model")
        self.assertEqual(code, 2)
        start.assert_not_called()
        self.assertIn("frozen on purpose", output)

    def test_data_pull_rejects_an_unknown_source(self):
        code, output = run_cli("data", "pull", "not_a_source")
        self.assertEqual(code, 2)
        self.assertIn("synoptic", output)


class MirrorTests(unittest.TestCase):
    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.api, self.training = root / "api", root / "training"
        (self.api / "core").mkdir(parents=True)
        (self.api / "services").mkdir()
        (self.training / "pkg").mkdir(parents=True)
        self.content = b"def f():\n    return 1\n"
        self._write("same", self.content, self.content)
        self._write("crlf", self.content.replace(b"\n", b"\r\n"), self.content)
        self._write("drift", self.content, self.content + b"x = 2\n")
        self._record({"same": self.content, "crlf": self.content, "drift": self.content})

    def _write(self, name, api_bytes, training_bytes):
        (self.api / "services" / f"{name}.py").write_bytes(api_bytes)
        (self.training / "pkg" / f"{name}.py").write_bytes(training_bytes)

    def _record(self, recorded):
        pairs = [{"name": name, "api_path": f"services/{name}.py", "training_path": f"pkg/{name}.py",
                  "sha256": hashlib.sha256(data).hexdigest(), "invalidates": ["some_model"]} for name, data in recorded.items()]
        (self.api / "core" / "contract_mirrors.json").write_text(json.dumps({"schema": "contract-mirrors-1", "pairs": pairs}, indent=2))

    def states(self):
        return {state["name"]: state["status"] for state in mirrors.check(self.api, self.training)}

    def test_line_endings_alone_are_not_drift(self):
        self.assertEqual(self.states(), {"same": mirrors.OK, "crlf": mirrors.LINE_ENDINGS, "drift": mirrors.DIFFER})

    def test_a_checksum_recorded_from_a_crlf_copy_is_reported_stale(self):
        self._record({"same": self.content.replace(b"\n", b"\r\n")})
        self.assertEqual(self.states(), {"same": mirrors.STALE_RECORD})

    def test_sync_is_a_dry_run_without_yes(self):
        touched = mirrors.sync(self.api, "training", [], write=False, training=self.training)
        self.assertEqual([state["name"] for state in touched], ["drift"])
        self.assertEqual(self.states()["drift"], mirrors.DIFFER)

    def test_sync_copies_the_chosen_side_and_records_its_checksum(self):
        mirrors.sync(self.api, "training", [], write=True, training=self.training)
        self.assertEqual((self.api / "services" / "drift.py").read_bytes(), self.content + b"x = 2\n")
        self.assertEqual(self.states()["drift"], mirrors.OK)
        recorded = {pair["name"]: pair["sha256"] for pair in mirrors.load(self.api)["pairs"]}
        self.assertEqual(recorded["drift"], hashlib.sha256(self.content + b"x = 2\n").hexdigest())
        self.assertEqual(recorded["same"], hashlib.sha256(self.content).hexdigest())           # untouched pairs keep theirs

    def test_sync_from_api_goes_the_other_way_and_only_touches_the_named_pair(self):
        mirrors.sync(self.api, "api", ["drift"], write=True, training=self.training)
        self.assertEqual((self.training / "pkg" / "drift.py").read_bytes(), self.content)
        self.assertEqual((self.api / "services" / "crlf.py").read_bytes(), self.content.replace(b"\n", b"\r\n"))

    def test_sync_rejects_an_unknown_pair(self):
        with self.assertRaises(SystemExit):
            mirrors.sync(self.api, "api", ["nope"], write=True, training=self.training)

    def test_check_exit_code_follows_real_drift_only(self):
        args = SimpleNamespace(action="check", api_root=self.api)
        with patch.object(mirrors, "REPO_ROOT", self.training), patch.object(mirrors.check, "__defaults__", (self.training,)), redirect_stdout(StringIO()):
            self.assertEqual(mirrors.main(args), 1)
            mirrors.sync(self.api, "training", [], write=True, training=self.training)
            self.assertEqual(mirrors.main(args), 0)

    def test_the_real_mirrors_are_in_sync(self):
        api = mirrors.api_root()
        if api is None:
            self.skipTest("no API checkout beside this repo")
        failing = [state["name"] for state in mirrors.check(api) if state["status"] not in mirrors.PASSING]
        self.assertEqual(failing, [])


if __name__ == "__main__":
    unittest.main()
