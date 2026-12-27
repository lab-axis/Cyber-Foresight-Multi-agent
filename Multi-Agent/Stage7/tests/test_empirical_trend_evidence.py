from __future__ import annotations

import json
import sys
import unittest

from Stage7.case_cluster_statistics import rounded
from Stage7.empirical_trend_evidence import CASES, OUTPUT, _record, build_input, build_summary, direction
from Stage7.loaders import load_json


class EmpiricalTrendEvidenceTests(unittest.TestCase):
    @unittest.skipIf(sys.version_info < (3, 12), "the stored inputs are reproduced from Python 3.12 on")
    def test_one_record_is_added_and_the_rest_is_unchanged(self) -> None:
        for case in (CASES[0], CASES[5]):  # incidents and publications
            old, new = build_input(case, "ORIGINAL"), build_input(case, "WITH_RECORD")
            self.assertEqual(new["evidence_pack"]["evidence"], old["evidence_pack"]["evidence"] + new["added"])
            before, after = json.loads(old["forecast_data"]), json.loads(new["forecast_data"])
            self.assertEqual(after["evidence"][:-1], before["evidence"])
            self.assertEqual({key for key in before if before[key] != after[key]}, {"evidence", "retrieval_summary"})

    def test_direction_requires_changes_that_never_go_both_ways(self) -> None:
        self.assertEqual([direction(counts) for counts in ([1, 2, 2], [3, 2, 1], [1, 2, 1], [1, 1, 1])],
                         ["increasing", "decreasing", "mixed", "flat"])

    def test_records_after_the_cutoff_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "published after"):
            _record(prefix="X", content="x", source="x", publication_date="2025-01-01", available_at="2025-01-01")

    def test_stored_summary_is_reproduced(self) -> None:
        self.assertEqual(rounded(build_summary()), load_json(OUTPUT / "summary.json"))


if __name__ == "__main__":
    unittest.main()
