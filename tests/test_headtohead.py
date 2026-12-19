"""The shared head-to-head rules, independent of any one family."""
import unittest

import numpy as np

from pipeline import headtohead as h2h


def scenario(cand_noise, inc_noise, days=40, per_day=30, seed=3):
    rng = np.random.default_rng(seed)
    n = days * per_day
    actual = rng.uniform(5, 30, n)
    day = np.repeat([f"2026-10-{d % 28 + 1:02d}-{d}" for d in range(days)], per_day)
    return actual, actual + rng.normal(0, cand_noise, n), actual + rng.normal(0, inc_noise, n), day


def judge(actual, cand, inc, day, **kw):
    return h2h.judge(family="x", actual=actual, candidate_pred=cand, incumbent_pred=inc, days=day, **kw)


def gate(report, name):
    return next(g for g in report["gates"] if g["name"] == name)


class JudgeTests(unittest.TestCase):
    def test_a_clearly_better_candidate_passes(self):
        report = judge(*scenario(1.0, 2.0), incumbent_training_end="2026-09-01")
        self.assertTrue(report["overall_pass"], report["failed_gates"])

    def test_an_equal_candidate_fails_the_improvement_gates(self):
        report = judge(*scenario(1.0, 1.0), incumbent_training_end="2026-09-01")
        self.assertFalse(report["overall_pass"])
        # Two independent draws of the same quality can differ by a percent or two by chance; the resampling gate is what rejects that.
        self.assertIn("improvement_is_not_just_luck_of_the_weather", report["failed_gates"])

    def shrunk(self, factor):
        """Candidate errors are `factor` times the live model's on every row: a small, perfectly consistent improvement."""
        actual, _, inc, day = scenario(1.0, 1.0)
        return actual, actual + factor * (inc - actual), inc, day

    def test_a_small_consistent_improvement_now_passes(self):
        report = judge(*self.shrunk(0.97), incumbent_training_end="2026-09-01")          # 3% lower error on every row
        self.assertTrue(report["overall_pass"], report["failed_gates"])
        self.assertEqual(gate(report, "mae_1pct_better")["status"], "pass")

    def test_the_old_five_percent_bar_is_still_available_for_changes_of_approach(self):
        report = judge(*self.shrunk(0.97), incumbent_training_end="2026-09-01", improvement=0.05)
        self.assertFalse(report["overall_pass"])
        self.assertEqual(report["failed_gates"], ["mae_5pct_better"])

    def test_a_gain_under_one_percent_still_fails(self):
        report = judge(*self.shrunk(0.995), incumbent_training_end="2026-09-01")
        self.assertIn("mae_1pct_better", report["failed_gates"])

    def test_a_gain_that_does_not_survive_resampling_fails_even_above_one_percent(self):
        actual, _, _, day = scenario(1.0, 1.0)
        rng = np.random.default_rng(11)
        inc = actual + rng.normal(0, 1.0, len(actual))
        cand = actual + rng.normal(0, 0.985, len(actual))        # ~1.5% better on average, but independent noise
        report = judge(actual, cand, inc, day, incumbent_training_end="2026-09-01")
        self.assertEqual(gate(report, "improvement_is_not_just_luck_of_the_weather")["status"], "fail")
        self.assertFalse(report["overall_pass"])

    def test_too_few_days_fails_even_with_a_big_win(self):
        report = judge(*scenario(1.0, 3.0, days=5, per_day=200))
        self.assertIn("enough_different_days", report["failed_gates"])

    def test_unknown_live_training_window_is_deferred_not_hidden(self):
        self.assertEqual(gate(judge(*scenario(1.0, 2.0)), "live_model_had_not_seen_these_rows")["status"], "deferred")

    def test_the_critical_subset_gate_catches_a_model_that_is_worse_where_it_matters(self):
        actual, cand, inc, day = scenario(1.0, 2.0)
        mask = actual < 12
        cand = cand.copy()
        cand[mask] = actual[mask] + 6.0                      # great overall, terrible on the critical rows
        report = judge(actual, cand, inc, day, subset=mask, subset_gate="dry_fuel_mae_no_worse")
        self.assertEqual(gate(report, "dry_fuel_mae_no_worse")["status"], "fail")

    def test_a_tiny_subset_is_deferred(self):
        actual, cand, inc, day = scenario(1.0, 2.0)
        mask = np.zeros(len(actual), dtype=bool)
        mask[:10] = True
        self.assertEqual(gate(judge(actual, cand, inc, day, subset=mask), "critical_subset_mae_no_worse")["status"], "deferred")


if __name__ == "__main__":
    unittest.main()


class StressTests(unittest.TestCase):
    """Typical and extreme weather are scored side by side; the balanced score weights them 50/50."""

    def setUp(self):
        rng = np.random.default_rng(4)
        self.days = np.repeat(np.arange(80), 20)
        self.actual = rng.normal(12, 4, len(self.days))
        self.extreme = np.tile(np.array([False] * 15 + [True] * 5), 80)

    def test_balanced_mae_is_half_typical_plus_half_extreme(self):
        cand = self.actual + np.where(self.extreme, 3.0, 1.0)
        live = self.actual + np.where(self.extreme, 2.0, 1.0)
        out = h2h.stress(self.actual, cand, live, self.days, self.extreme)
        self.assertAlmostEqual(out["typical"]["candidate"]["mae"], 1.0)
        self.assertAlmostEqual(out["extreme"]["candidate"]["mae"], 3.0)
        self.assertAlmostEqual(out["balanced"]["candidate"], 2.0)
        self.assertAlmostEqual(out["balanced"]["live_model"], 1.5)
        self.assertGreater(out["balanced_diff_range"]["low"], 0)           # worse on balanced for every resample

    def test_a_model_that_is_worse_only_in_extremes_fails_that_gate_even_if_better_overall(self):
        cand = self.actual + np.where(self.extreme, 4.0, 0.2)
        live = self.actual + np.where(self.extreme, 2.0, 1.0)
        report = h2h.judge(family="x", actual=self.actual, candidate_pred=cand, incumbent_pred=live, days=self.days,
                                    extreme=self.extreme, incumbent_training_end="2020-01-01")
        gate = next(g for g in report["gates"] if g["name"] == "extreme_weather_mae_no_worse")
        self.assertEqual(gate["status"], "fail")
        self.assertIn("extreme_weather_mae_no_worse", report["failed_gates"])

    def test_too_few_extreme_days_defers_the_gate(self):
        extreme = np.zeros(len(self.days), dtype=bool)
        extreme[:200] = True                                                # 10 days only
        report = h2h.judge(family="x", actual=self.actual, candidate_pred=self.actual + 1, incumbent_pred=self.actual + 2,
                                    days=self.days, extreme=extreme, incumbent_training_end="2020-01-01")
        gate = next(g for g in report["gates"] if g["name"] == "extreme_weather_mae_no_worse")
        self.assertEqual(gate["status"], "deferred")

    def test_without_an_extreme_mask_nothing_changes(self):
        report = h2h.judge(family="x", actual=self.actual, candidate_pred=self.actual + 1, incumbent_pred=self.actual + 2,
                                    days=self.days, incumbent_training_end="2020-01-01")
        self.assertNotIn("extreme_weather_mae_no_worse", [g["name"] for g in report["gates"]])
        self.assertNotIn("stress", report["metrics"])
