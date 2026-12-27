from __future__ import annotations

import sys
import unittest

from Stage1.cases import MAIN_STAGE1_CASES
from Stage7.case_cluster_statistics import rounded
from Stage7.extension_cases import CASES, OUTPUT, build_summary, check, read_literature
from Stage7.loaders import load_json


class ExtensionCasesTests(unittest.TestCase):
    def test_every_threat_is_new_and_appears_once(self) -> None:
        threats = [case.threat.lower() for case in CASES]
        self.assertEqual(len(set(threats)), 8)
        self.assertFalse(set(threats) & {case.threat.lower() for case in MAIN_STAGE1_CASES})

    def test_each_case_has_a_supporting_and_a_limiting_finding(self) -> None:
        self.assertEqual({case: set(rows) for case, rows in read_literature().items()},
                         {case.case_id: {"SUPPORT", "CHALLENGE"} for case in CASES})

    @unittest.skipIf(sys.version_info < (3, 12), "the stored inputs are reproduced from Python 3.12 on")
    def test_inputs_and_stored_outputs_are_reproduced(self) -> None:
        check()

    def test_stored_summary_is_reproduced(self) -> None:
        self.assertEqual(rounded(build_summary()), load_json(OUTPUT / "summary.json"))


if __name__ == "__main__":
    unittest.main()
