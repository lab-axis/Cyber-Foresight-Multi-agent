from __future__ import annotations

import unittest

from Stage7.case_cluster_statistics import rounded
from Stage7.condition_runs import lens_jobs, replay
from Stage7.config import SENSITIVITY_CASE_IDS
from Stage7.loaders import load_json
from Stage7.main_case_seed_robustness import main_arm
from Stage7.prompt_remaining_cases import CASES, DESIGN, build_summary


class PromptRemainingCasesTests(unittest.TestCase):
    def test_cases_complete_the_representative_subset(self) -> None:
        self.assertEqual(len(CASES), 4)
        self.assertFalse(set(CASES) & set(SENSITIVITY_CASE_IDS))

    def test_stored_outputs_belong_to_the_rebuilt_inputs(self) -> None:
        self.assertEqual(replay(lens_jobs(DESIGN, main_arm)), len(DESIGN.runs()) * 3)

    def test_stored_summary_is_reproduced(self) -> None:
        self.assertEqual(rounded(build_summary()), load_json(DESIGN.folder / "summary.json"))


if __name__ == "__main__":
    unittest.main()
