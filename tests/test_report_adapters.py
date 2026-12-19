"""smf-report-1: one summary shape out of three different report shapes."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import paths
from pipeline import registry
from smf import report

GATES_REPORT = {
    "model_family": "glm", "advisory_only": True, "row_count": 1000,
    "scores": {"offset_only": 0.116, "climatological_monthly": 0.109, "candidate": 0.105},
    "gates": [{"name": "beats_offset", "status": "pass", "point_estimate_delta": -0.011},
              {"name": "beats_climatology", "status": "fail"},
              {"name": "prospective_shadow", "status": "deferred"},
              {"name": "labels", "status": "assumed_from_label_pipeline"}],
    "overall_pass": False,
}
CHECKS_REPORT = {
    "status": "final_evaluation", "pass": True, "checks": {"same_rows": True, "mae_5pct_better": True},
    "dataset_sha256": "abc", "samples": 500, "prospective_shadow_required": True,
    "metrics": {"candidate": {"mae": 2.5, "rmse": 3.7, "bias": -0.4, "r2": 0.57, "by_lead": {"1": 2.0}},
                "incumbent_control": {"mae": 2.6, "rmse": 3.6, "bias": 0.0, "r2": 0.59},
                "physics": {"mae": 5.1, "rmse": 6.3, "bias": 3.2, "r2": -0.2}},
}
ESCAPE_REPORT = {
    "version": "fire-escape-1.0.0", "generated_at": "2026-11-10T00:05:04Z", "dataset": {"sha256": "d2af", "fires": 1218195},
    "targets": {"escape_10ac": {
        "holdout": {"model": {"auc": 0.892, "brier_skill": 0.022}, "monthly_rate": {"auc": 0.765},
                    "pfdi_only": {"auc": 0.783}, "reliability": [{"n": 1}], "years": {"test": [2017]}},
        "cross_validation": {"model": {"auc": 0.887, "brier_skill": 0.024}}}},
}
NERIS_TEST = {"outcomes": {"neris_acres_10": {"model:escape_10ac": {"auc": 0.907}, "pfdi_only": {"auc": 0.815}, "erc_only": {"auc": None}}}}


def target_for(adapter, native, name="report.json", extra=None):
    folder = Path(tempfile.mkdtemp())
    path = folder / name
    path.write_text(json.dumps(native), encoding="utf-8")
    for other, body in (extra or {}).items():
        (folder / other).write_text(json.dumps(body), encoding="utf-8")
    return registry.TrainTarget(model_type=f"model_{adapter}", label=f"Model ({adapter})", module="platform",
                                report_path=path, report_adapter=adapter)


class AdapterTests(unittest.TestCase):
    def test_every_summary_has_the_same_keys(self):
        summaries = [report.summarize(target_for("gates", GATES_REPORT)), report.summarize(target_for("checks", CHECKS_REPORT)),
                     report.summarize(target_for("fire_escape", ESCAPE_REPORT))]
        keys = {"schema", "model", "label", "version", "generated_at", "dataset", "headline", "metrics", "baselines", "gates",
                "overall_pass", "independent_test", "advisory_only", "source_report", "adapter"}
        for summary in summaries:
            self.assertEqual(set(summary), keys, summary["adapter"])
            self.assertEqual(summary["schema"], "smf-report-1")
            json.dumps(summary)                                            # plain data, ready to send or store

    def test_gates_shape(self):
        summary = report.summarize(target_for("gates", GATES_REPORT))
        self.assertEqual([gate["status"] for gate in summary["gates"]], ["pass", "fail", "deferred", "deferred"])
        self.assertIs(summary["overall_pass"], False)
        self.assertEqual(summary["dataset"]["rows"], 1000)
        headline = summary["headline"]                                     # a loss: the lowest-scoring baseline is the one to beat
        self.assertEqual((headline["value"], headline["baseline"], headline["baseline_value"]), (0.105, "climatological_monthly", 0.109))
        self.assertTrue(report.beats_baseline(headline))
        self.assertEqual(sorted(b["name"] for b in summary["baselines"]), ["climatological_monthly", "offset_only"])
        self.assertIn("point_estimate_delta=-0.011", summary["gates"][0]["detail"])

    def test_a_report_with_no_verdict_gets_none_never_a_guess(self):
        native = {key: value for key, value in GATES_REPORT.items() if key != "overall_pass"}
        self.assertIsNone(report.summarize(target_for("gates", native))["overall_pass"])
        self.assertEqual(report.verdict(report.summarize(target_for("gates", native))), "no verdict")

    def test_checks_shape(self):
        summary = report.summarize(target_for("checks", CHECKS_REPORT))
        self.assertIs(summary["overall_pass"], True)
        self.assertEqual([(gate["name"], gate["status"]) for gate in summary["gates"]], [("same_rows", "pass"), ("mae_5pct_better", "pass")])
        self.assertEqual([m["name"] for m in summary["metrics"]], ["mae", "rmse", "bias", "r2"])       # scalars only, no per-lead tables
        self.assertEqual((summary["headline"]["baseline"], summary["headline"]["baseline_value"]), ("incumbent_control", 2.6))
        self.assertEqual(summary["dataset"], {"sha256": "abc", "rows": 500})
        self.assertTrue(summary["advisory_only"])

    def test_fire_escape_shape_with_its_independent_test(self):
        target = target_for("fire_escape", ESCAPE_REPORT, name="fire_escape_county_evaluation.json",
                            extra={"fire_escape_county_neris_test.json": NERIS_TEST})
        summary = report.summarize(target)
        self.assertEqual((summary["version"], summary["generated_at"]), ("fire-escape-1.0.0", "2026-11-10T00:05:04Z"))
        self.assertIsNone(summary["overall_pass"])
        self.assertEqual((summary["headline"]["value"], summary["headline"]["baseline"]), (0.892, "pfdi_only"))   # the best baseline
        self.assertIn("escape_10ac AUC, cross-validation", [m["name"] for m in summary["metrics"]])
        test = summary["independent_test"]
        self.assertEqual(test["metrics"][0]["value"], 0.907)
        self.assertEqual([b["name"] for b in test["baselines"]], ["pfdi_only"])                       # a null score is left out
        self.assertIsNone(report.summarize(target_for("fire_escape", ESCAPE_REPORT))["independent_test"])

    def test_no_adapter_or_no_report_gives_no_summary(self):
        self.assertIsNone(report.summarize(target_for("none", GATES_REPORT)))
        target = target_for("gates", GATES_REPORT)
        target.report_path.unlink()
        self.assertIsNone(report.summarize(target))

    def test_a_report_is_recorded_in_the_history_once(self):
        with patch.object(paths, "EXPERIMENTS_DIR", Path(tempfile.mkdtemp())):
            summary = report.summarize(target_for("checks", CHECKS_REPORT))
            self.assertTrue(report.record_run(summary))
            self.assertFalse(report.record_run(summary))
            from pipelines.experiment_log import read_experiments
            rows = read_experiments(summary["model"])
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["metrics"]["MAE"], rows[0]["metrics"]["overall_pass"]), (2.5, True))

    def test_the_table_and_the_full_view_print(self):
        from contextlib import redirect_stdout
        from io import StringIO
        out = StringIO()
        with redirect_stdout(out):
            summaries = [report.summarize(target_for("gates", GATES_REPORT)), report.summarize(target_for("checks", CHECKS_REPORT))]
            report.print_table(summaries)
            report.print_one(summaries[1])
            report.print_table([])
        text = out.getvalue()
        self.assertIn("FAIL", text)
        self.assertIn("1 pass, 1 fail, 2 deferred", text)
        self.assertIn("MAE 2.5 vs incumbent_control 2.6 (better)", text)
        self.assertIn("No reports yet", text)

    def test_every_registered_adapter_name_exists(self):
        for target in registry.TRAIN_TARGETS:
            self.assertIn(target.report_adapter, {"none", *report.ADAPTERS}, target.model_type)
            if target.report_adapter != "none":
                self.assertIsNotNone(target.report_path, target.model_type)


if __name__ == "__main__":
    unittest.main()
