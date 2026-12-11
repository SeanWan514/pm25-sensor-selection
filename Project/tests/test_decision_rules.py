"""Regression tests for boundaries and ties in the network comparisons."""

from itertools import combinations
import unittest

import numpy as np
import pandas as pd

from experiment import STATIONS, choose
from geographic_benchmark import rank_by_coverage
from ms3_robustness import budget_cutoff


class NetworkSelectionTests(unittest.TestCase):
    def select(self, rows):
        candidates = pd.DataFrame(
            rows, columns=["network", "mean_mae", "min_recall", "max_fpr"],
        )
        return choose(candidates, cap=0.10, allowance=0.05)

    def test_selection_includes_both_boundaries(self):
        selected = self.select([
            ("over-fpr-cap", 98.0, 0.99, 0.101),
            ("at-fpr-cap", 100.0, 0.80, 0.10),
            ("at-mae-allowance", 105.0, 0.90, 0.10),
            ("over-mae-allowance", 105.01, 1.00, 0.09),
        ])
        self.assertEqual(selected["unconstrained"], "over-fpr-cap")
        self.assertEqual(selected["accuracy"], "at-fpr-cap")
        self.assertEqual(selected["reliability"], "at-mae-allowance")
        self.assertEqual(selected["feasible_count"], 3)
        self.assertEqual(selected["within_allowance_count"], 2)

    def test_selection_breaks_ties_independently_of_input_order(self):
        rows = [
            ("accuracy-b", 100.0, 0.80, 0.09),
            ("reliability-b", 104.0, 0.95, 0.09),
            ("accuracy-a", 100.0, 0.80, 0.09),
            ("reliability-a", 104.0, 0.95, 0.09),
            ("higher-error", 104.5, 0.95, 0.09),
        ]
        for ordering in (rows, rows[::-1]):
            with self.subTest(first_network=ordering[0][0]):
                selected = self.select(ordering)
                self.assertEqual(selected["accuracy"], "accuracy-a")
                self.assertEqual(selected["reliability"], "reliability-a")


class MatchedBudgetTests(unittest.TestCase):
    def test_tied_scores_never_exceed_the_false_alarm_budget(self):
        negative_scores = np.array([2.0, 5.0, 5.0, 6.0])
        for budget, achieved in ((0, 0), (2, 1), (3, 3), (4, 4)):
            with self.subTest(budget=budget):
                cutoff = budget_cutoff(negative_scores, budget)
                false_alarms = np.count_nonzero(negative_scores > cutoff)
                self.assertEqual(false_alarms, achieved)
                self.assertLessEqual(false_alarms, budget)


class GeographicCoverageTests(unittest.TestCase):
    def test_geographic_ranking_keeps_all_four_tied_networks(self):
        triples = {"+".join(sites): sites for sites in combinations(STATIONS, 3)}
        ranking = rank_by_coverage(triples)
        tied = ranking.loc[ranking["geographic_tie"], "network"]
        self.assertEqual(len(ranking), 220)
        self.assertEqual(tied.tolist(), [
            "Changping+Guanyuan+Huairou",
            "Changping+Guanyuan+Shunyi",
            "Dingling+Guanyuan+Huairou",
            "Dingling+Guanyuan+Shunyi",
        ])
