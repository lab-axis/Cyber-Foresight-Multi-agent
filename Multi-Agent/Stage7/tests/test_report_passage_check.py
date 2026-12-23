from __future__ import annotations

import unittest

from Stage7.loaders import load_json
from Stage7.report_passage_check import OUTPUT, build, check_passages, load_passages, load_reports


class ReportPassageCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = load_passages()
        syntheses, cls.records = load_reports()
        cls.reports = {key: synthesis["strategic_intelligence_report"] for key, synthesis in syntheses.items()}

    def changed(self, index: int, **values: str) -> list[dict[str, str]]:
        return [{**row, **values} if i == index else row for i, row in enumerate(self.rows)]

    def test_archived_table_passes(self) -> None:
        check_passages(self.rows, self.reports, self.records)

    def test_missing_passage_is_detected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing from the table"):
            check_passages(self.rows[1:], self.reports, self.records)

    def test_quotation_must_occur_in_a_cited_record(self) -> None:
        with self.assertRaisesRegex(ValueError, "quotation"):
            check_passages(self.changed(0, quotation="not in the record"), self.reports, self.records)

    def test_unsupported_passage_must_be_corrected(self) -> None:
        index = next(i for i, row in enumerate(self.rows) if not row["corrected_passage"])
        with self.assertRaisesRegex(ValueError, "do not match"):
            check_passages(self.changed(index, verdict="PARTIAL_SUPPORT"), self.reports, self.records)

    def test_stored_results_are_reproduced(self) -> None:
        summary, edition = build()
        stored = load_json(OUTPUT / "summary.json")
        self.assertEqual({k: v for k, v in summary.items() if k != "time_frame_clarifications"},
                         {k: v for k, v in stored.items() if k != "time_frame_clarifications"})
        self.assertEqual(edition, (OUTPUT / "corrected_reports.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
