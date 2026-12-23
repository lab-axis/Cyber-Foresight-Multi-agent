from __future__ import annotations

import itertools
import unittest

from Stage7.case_cluster_statistics import SEEDS, policy, rounded
from Stage7.loaders import load_json
from Stage7.policy_gate_analysis import (
    ADVANCED, OUTPUT, build_summary, equal_weight_sum, gate_bypass, gate_state, hold_on_unresolved_adoption,
    loss_ratio_region, pilot_on_challenged_adoption,
)


STATES = list(itertools.product((-1, 0, 1), repeat=3))


class PolicyGateAnalysisTests(unittest.TestCase):
    def test_policy_never_advances_without_both_critical_gates(self) -> None:
        for stances in STATES:
            if policy(stances) in ADVANCED:
                self.assertEqual(gate_state(stances), "supported")

    def test_alternatives_change_only_the_adoption_branch(self) -> None:
        for rule, changed in ((hold_on_unresolved_adoption, (1, 1, 0)), (pilot_on_challenged_adoption, (1, 1, -1))):
            self.assertEqual([s for s in STATES if rule(s) != policy(s)], [changed])
        self.assertEqual(equal_weight_sum((1, 0, 1)), "RECOMMEND_PILOT")

    def test_bypassing_a_gate_lists_only_changed_recommendations(self) -> None:
        runs = {seed: {("case", "KR"): (-1, 1, 0), ("case", "EU"): (1, 1, 1)} for seed in SEEDS}
        changes = gate_bypass(runs)
        self.assertEqual(len(changes), len(SEEDS))
        self.assertEqual({(c["gate"], c["from"], c["to"]) for c in changes},
                         {("technical", "DO_NOT_RECOMMEND", "RECOMMEND_PILOT")})

    def test_loss_region_widens_with_reliability(self) -> None:
        region = loss_ratio_region(steps=20)
        lower = [region[key]["c_over_a"][0] for key in ("0.6", "0.7", "0.8", "0.9")]
        self.assertEqual(lower, sorted(lower, reverse=True))

    def test_stored_summary_is_reproduced(self) -> None:
        self.assertEqual(rounded(build_summary()), load_json(OUTPUT))


if __name__ == "__main__":
    unittest.main()
