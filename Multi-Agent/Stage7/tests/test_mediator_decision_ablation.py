from __future__ import annotations

import json
import sys
import unittest
from collections import Counter

from Stage4.context_input import build_context_stage4_evaluation_payload
from Stage7.case_cluster_statistics import policy, rounded
from Stage7.condition_runs import ROOT, lens_jobs, replay
from Stage7.loaders import load_json, load_main_case_bundles
from Stage7.mediator_decision_ablation import DESIGN, RECORDED, arms, build_summary
from Stage7.main_case_seed_robustness import reference_runs


class MediatorDecisionAblationTests(unittest.TestCase):
    @unittest.skipIf(sys.version_info < (3, 12), "the stored inputs are reproduced from Python 3.12 on")
    def test_only_the_content_of_the_mediator_is_removed(self) -> None:
        adjudications = 0
        for bundle in load_main_case_bundles(ROOT):
            for before, after in zip(bundle.contextual_objects, arms()[bundle.case_id].contextual_objects, strict=True):
                old = build_context_stage4_evaluation_payload(decision_object=before)
                new = build_context_stage4_evaluation_payload(decision_object=after)
                self.assertEqual({key for key in old if old[key] != new[key]}, {"decision_object"})
                old, new = old["decision_object"], new["decision_object"]
                self.assertLessEqual({key for key in old if old[key] != new[key]},
                                     {"decision_object_id", "stage2_critique_summary", "unresolved_evidence_gaps"})
                text = json.dumps(new, ensure_ascii=False)
                for item in before["stage2_critique_summary"]["final_mediator_adjudications"]:
                    adjudications += 1
                    self.assertNotIn(item["rationale"], text)
        self.assertGreater(adjudications, 0)

    @unittest.skipIf(sys.version_info < (3, 12), "the stored inputs are reproduced from Python 3.12 on")
    def test_stored_outputs_belong_to_the_rebuilt_inputs(self) -> None:
        jobs = lens_jobs(DESIGN, lambda case_id, variant, seed: arms()[case_id])
        self.assertEqual(replay(jobs), len(jobs) * 3)

    def test_simulation_uses_the_recorded_recommendations(self) -> None:
        most_frequent = lambda run: Counter(map(policy, run.values())).most_common(1)[0][0]
        for case, stances in RECORDED.items():
            self.assertEqual(Counter(map(policy, stances)), Counter(most_frequent(run[case]) for run in reference_runs().values()))

    def test_stored_summary_is_reproduced(self) -> None:
        self.assertEqual(rounded(build_summary()), load_json(DESIGN.folder / "summary.json"))


if __name__ == "__main__":
    unittest.main()
