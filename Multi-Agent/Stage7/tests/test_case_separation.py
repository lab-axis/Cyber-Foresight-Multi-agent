from __future__ import annotations

import unittest

from Stage7.case_separation import OUTPUT, SEEDS, build_summary, load_runs, separation_test
from Stage7.loaders import load_json


class CaseSeparationTests(unittest.TestCase):
    def test_runs_that_depend_on_the_case_are_separated(self) -> None:
        cases = [f"case-{i}" for i in range(6)]
        runs = {(case, seed): (case,) * 3 for case in cases for seed in SEEDS}
        result = separation_test(runs, [cases], 2_000)
        self.assertEqual(result["agreement_same_case"], 1)
        self.assertEqual(result["agreement_different_cases"], 0)
        self.assertLess(result["p"], 0.01)

    def test_identical_runs_give_no_evidence_of_separation(self) -> None:
        cases = ["a", "b", "c"]
        runs = {(case, seed): ("HOLD",) * 3 for case in cases for seed in SEEDS}
        self.assertEqual(separation_test(runs, [cases], 100)["p"], 1)

    def test_stored_summary_matches_the_stored_runs(self) -> None:
        self.assertEqual(len(load_runs()), 45)
        stored, computed = load_json(OUTPUT), build_summary(20_000, 100)
        self.assertEqual(stored["cases"], computed["cases"])
        for name in ("all_cases", "within_each_set"):
            for key in ("agreement_same_case", "agreement_different_cases"):
                self.assertAlmostEqual(stored[name][key], computed[name][key], places=12)
            self.assertAlmostEqual(stored[name]["p"], computed[name]["p"], delta=0.01)


if __name__ == "__main__":
    unittest.main()
