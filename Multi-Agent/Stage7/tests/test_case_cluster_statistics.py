from __future__ import annotations

import itertools
import unittest
from statistics import mean, median

from Stage7.case_cluster_statistics import (
    OUTPUT, SEEDS, build_summary, exact_case_bootstrap, permutation_test, policy, rounded, share_of_hold_test,
)
from Stage7.loaders import load_json


SCENARIOS = ("KR", "EU", "US")


def condition(stances_by_case, seeds=SEEDS):
    return {seed: {(case, s): stances for case, stances in stances_by_case.items() for s in SCENARIOS} for seed in seeds}


class CaseClusterStatisticsTests(unittest.TestCase):
    def test_policy_gates(self) -> None:
        self.assertEqual(policy((1, 1, 1)), "RECOMMEND")
        self.assertEqual(policy((1, 1, 0)), "RECOMMEND_PILOT")
        self.assertEqual(policy((1, 1, -1)), "HOLD")
        self.assertEqual(policy((0, 1, 1)), "HOLD")
        self.assertEqual(policy((-1, 1, 1)), "DO_NOT_RECOMMEND")

    def test_exact_bootstrap_equals_enumeration_of_all_draws(self) -> None:
        values, cases = [0.0, 0.5, 1.0, 1.0, 0.25, 0.75], ["a", "a", "b", "b", "c", "c"]
        groups = {"a": [0.0, 0.5], "b": [1.0, 1.0], "c": [0.25, 0.75]}
        for aggregate in (mean, median):
            draws = sorted(
                aggregate([x for case in draw for x in groups[case]]) for draw in itertools.product("abc", repeat=3)
            )
            expected = [draws[-(-len(draws) * k // 40) - 1] for k in (1, 39)]
            result = exact_case_bootstrap(values, cases, aggregate)
            self.assertEqual(result["percentile_interval"], expected)
            self.assertEqual(result["equal_probability_ordered_draws"], len(draws))

    def test_identical_conditions_give_no_evidence_of_a_difference(self) -> None:
        same = condition({"a": (1, 1, 0), "b": (0, 1, 1), "c": (1, 1, 1)})
        for measure in permutation_test(same, same).values():
            self.assertEqual(measure["excess"], 0)
            self.assertEqual(measure["exact_p"], 1)
        self.assertEqual(share_of_hold_test(same, same), 1)

    def test_separated_conditions_reach_the_smallest_p_value(self) -> None:
        first = condition({"a": (1, 1, 1), "b": (1, 1, 1), "c": (1, 1, 1)})
        second = condition({"a": (0, 0, 0), "b": (0, 0, 0), "c": (0, 0, 0)})
        result = permutation_test(first, second)["recommendation"]
        self.assertEqual((result["within_first"], result["within_second"], result["between"]), (1, 1, 0))
        self.assertAlmostEqual(result["exact_p"], (2 / 20) ** 3)
        self.assertEqual(share_of_hold_test(first, second), 2 / 2**3)

    def test_stored_summary_is_reproduced(self) -> None:
        self.assertEqual(rounded(build_summary()), load_json(OUTPUT))


if __name__ == "__main__":
    unittest.main()
