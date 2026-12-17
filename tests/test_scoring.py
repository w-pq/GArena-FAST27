import math
import unittest
from dataclasses import replace

from garena.formats import CurveTable, SerialTable, TargetSpec
from garena.grid import config_key
from garena.scoring import (
    SubsetObservation, rank_observations, rank_subset_configs, recall_gradient, retention_count,
)


class SubsetScoringTests(unittest.TestCase):
    def setUp(self):
        self.target = TargetSpec("qps", 100, 1000, 0.9)
        self.first = SubsetObservation(
            {"M": 8, "efConstruction": 16}, 100, 0.925, 10, [(10, 0.925), (20, 0.975)]
        )
        self.second = SubsetObservation(
            {"M": 8, "efConstruction": 64}, 50, 0.925, 10, [(10, 0.925), (15, 0.975)]
        )
        self.rows = [self.first, self.second]

    def test_recall_gradient_sorts_and_ignores_flat_intervals(self):
        curve = [(30, 0.95), (20, 0.90), (10, 0.80), (40, 0.950001)]
        self.assertAlmostEqual(recall_gradient(curve, 0.9), (10 / 2 + 10) / (0.1 / 2 + 0.05))
        self.assertIsNone(recall_gradient([(2, 0.9), (5, 0.900001)], 0.9))
        self.assertIsNone(recall_gradient([], 0.9))

    def test_score_components_and_default_equal_weight(self):
        ranked = rank_observations(self.rows, self.target)
        first = next(x for x in ranked if x.config == self.first.config)
        self.assertAlmostEqual(first.gradient, 200)
        self.assertAlmostEqual(first.normalized_gradient, 1 / (1 + 200 / 150))
        self.assertAlmostEqual(first.normalized_performance, 0.5)
        self.assertAlmostEqual(first.normalized_recall_surplus, 0.25)
        self.assertAlmostEqual(first.composite_score, (0.5 + 1 / (1 + 200 / 150) + 0.25) / 3)

    def test_endpoints_have_no_bonus(self):
        for alpha, winner, expected in [(1, self.first, 0.5), (0, self.second, 0.6)]:
            result = rank_observations(self.rows, self.target, alpha)
            self.assertEqual(result[0].config, winner.config)
            self.assertAlmostEqual(result[0].composite_score, expected)

    def test_unreachable_does_not_affect_normalization(self):
        bad = replace(self.first, performance=1, actual_recall=0.8)
        result = rank_observations([bad, *self.rows], self.target)
        self.assertEqual(result[:-1], rank_observations(self.rows, self.target))
        self.assertFalse(result[-1].reachable)
        self.assertEqual(result[-1].composite_score, 0)

    def test_latency_prefers_smaller_values(self):
        ranked = rank_observations(self.rows, replace(self.target, objective="latency"), 1)
        self.assertEqual(ranked[0].config, self.second.config)
        self.assertAlmostEqual(ranked[0].normalized_performance, 0.5)

    def test_missing_gradient_uses_sp_and_ties_are_stable(self):
        rows = [replace(x, curve=[], performance=50) for x in reversed(self.rows)]
        result = rank_observations(rows, self.target)
        self.assertEqual([x.config for x in result], [x.config for x in rows])
        for x in result:
            self.assertIsNone(x.gradient)
            self.assertEqual(x.composite_score, x.normalized_performance)
        result = rank_observations([replace(self.first, curve=[]), self.second], self.target)
        self.assertAlmostEqual(next(x.composite_score for x in result if x.gradient is None), 0.5)

    def test_recall_surplus_and_width_in_combined_score(self):
        for key in ("efConstruction", "L"):
            rows = [replace(self.first, config={key: w}) for w in (16, 64)]
            results = rank_observations(rows, self.target)
            self.assertEqual(results[0].config, rows[1].config)
            self.assertAlmostEqual(results[0].composite_score - results[1].composite_score, 0.25 / 3)
            rows[1] = replace(rows[1], actual_recall=0.9)
            self.assertEqual(rank_observations(rows, self.target)[0].config, rows[0].config)

    def test_live_curves_use_the_same_scores(self):
        names = ["M", "efConstruction"]
        serial = SerialTable(names, [self.target], {
            config_key(r.config): {"targets": {self.target.column: r.performance}} for r in self.rows
        })
        curves = CurveTable(names, [
            dict(config=r.config, target_name=self.target.name, search_param=ef,
                 recall=recall, is_anchor=ef == r.anchor_search_param)
            for r in self.rows for ef, recall in r.curve
        ])
        ranked = rank_subset_configs(serial, curves, [x.config for x in self.rows], self.target)
        self.assertEqual(ranked, rank_observations(self.rows, self.target))
        with self.assertRaisesRegex(ValueError, "exactly one anchor"):
            rank_subset_configs(serial, CurveTable(names, []), [self.first.config], self.target)

    def test_retention_and_invalid_weight(self):
        self.assertEqual(retention_count(225, 0.5), 112)
        self.assertEqual(retention_count(224, 0.5), 112)
        for alpha in (math.nan, -0.1, 1.1):
            with self.assertRaises(ValueError):
                rank_observations(self.rows, self.target, alpha)


if __name__ == "__main__":
    unittest.main()
