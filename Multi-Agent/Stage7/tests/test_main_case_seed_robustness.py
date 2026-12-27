from __future__ import annotations

import unittest

from Stage7.case_cluster_statistics import rounded
from Stage7.loaders import load_json
from Stage7.main_case_seed_robustness import DESIGN, build_summary, check


class MainCaseSeedRobustnessTests(unittest.TestCase):
    def test_prompts_and_stored_outputs_belong_to_the_main_cases(self) -> None:
        check()

    def test_stored_summary_is_reproduced(self) -> None:
        self.assertEqual(rounded(build_summary()), load_json(DESIGN.folder / "summary.json"))


if __name__ == "__main__":
    unittest.main()
