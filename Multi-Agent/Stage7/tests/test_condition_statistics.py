from __future__ import annotations

import unittest

from Stage7.case_cluster_statistics import OUTPUT
from Stage7.condition_statistics import MAIN_CASES, holm, main_runs, permutation_test, sign_flip
from Stage7.loaders import load_json


class ConditionStatisticsTests(unittest.TestCase):
    def test_permutation_test_reproduces_the_stored_three_seed_tests(self) -> None:
        stored = load_json(OUTPUT)["permutation_tests"]
        isolated = list(main_runs().values())
        for name in ("joint", "policy_matched_joint", "context_free"):
            for measure in ("stance", "recommendation"):
                result = permutation_test(isolated, list(main_runs(name).values()), list(MAIN_CASES), measure)
                expected = stored[f"isolated_vs_{name}"][measure]
                self.assertAlmostEqual(result["exact_p"], expected["exact_p"], places=9)
                self.assertAlmostEqual(result["agreement_between"], expected["between"], places=9)

    def test_sign_flip_counts_all_sign_patterns(self) -> None:
        self.assertEqual(sign_flip([1.0, 1.0, 1.0]), 2 / 8)
        self.assertEqual(sign_flip([1.0, -1.0]), 1)

    def test_holm_adjustment_is_monotone(self) -> None:
        adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertEqual({key: round(value, 9) for key, value in adjusted.items()}, {"a": 0.03, "c": 0.06, "b": 0.06})


if __name__ == "__main__":
    unittest.main()
