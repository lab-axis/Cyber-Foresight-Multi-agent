from __future__ import annotations

import json
import sys
import unittest

from Stage7.case_cluster_statistics import rounded
from Stage7.condition_runs import lens_jobs, replay
from Stage7.loaders import load_json
from Stage7.publication_trend_correction import (
    CASES, DESIGN, OUTPUT, SEEDS, build_input, build_summary, decision_arm, trend_record, verdicts,
)


class PublicationTrendCorrectionTests(unittest.TestCase):
    @unittest.skipIf(sys.version_info < (3, 12), "the stored inputs are reproduced from Python 3.12 on")
    def test_only_the_trend_record_changes(self) -> None:
        for case in CASES:
            old, new = build_input(case, "ORIGINAL"), build_input(case, "CORRECTED")
            before, after = trend_record(old), trend_record(new)
            self.assertNotEqual(before["content"], after["content"])
            rest = lambda data: [item for item in data["evidence_pack"]["evidence"] if item != trend_record(data)]
            self.assertEqual(rest(old), rest(new))
            prompt_before, prompt_after = json.loads(old["forecast_data"]), json.loads(new["forecast_data"])
            changed = [x["evidence_id"] for x, y in zip(prompt_before.pop("evidence"), prompt_after.pop("evidence"), strict=True) if x != y]
            self.assertEqual(changed, [before["evidence_id"]])
            self.assertEqual(prompt_before, prompt_after)

    def test_verdicts(self) -> None:
        groups = {"a": ([1] * 5, [0] * 5), "b": ([1, 1, 0], [0, 0, 1]), "c": ([1, 1], [1, 1])}
        result = verdicts({"a": 0.001, "b": 0.5, "c": 1.0}, groups)
        self.assertEqual([result[case]["verdict"] for case in "abc"], ["changed", "tendency", "no detectable difference"])

    def test_stored_outputs_belong_to_the_rebuilt_inputs(self) -> None:
        jobs = [job for job in lens_jobs(DESIGN, decision_arm) if job.label.endswith(f"seed {SEEDS[0]}")]
        self.assertEqual(replay(jobs), len(jobs) * 3)

    def test_stored_summary_is_reproduced(self) -> None:
        self.assertEqual(rounded(build_summary()), load_json(OUTPUT / "summary.json"))


if __name__ == "__main__":
    unittest.main()
