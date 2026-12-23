"""Contribution of each branch of the decision policy, replayed on recorded stances (no inference).

The Stage 6 policy is applied unchanged. Each critical gate is bypassed in turn, alternative rules are
applied to the same stances, and the losses for which the two-gate rule is optimal are checked on a grid
against direct minimization of the expected loss.

Run from Multi-Agent:
  py -3 -m Stage7.policy_gate_analysis
"""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from fractions import Fraction
from typing import Any

from Stage7.case_cluster_statistics import ROOT, RESULTS, SEEDS, Key, Stances, load_runs, policy, write_summary
from Stage7.loaders import load_main_case_bundles
from Stage7.variants import baseline_record_map


OUTPUT = RESULTS / "policy_gate_analysis" / "summary.json"
VERSION = "policy-gate-analysis-v1"
ADVANCED = ("RECOMMEND", "RECOMMEND_PILOT")
RELIABILITIES = (Fraction(6, 10), Fraction(7, 10), Fraction(8, 10), Fraction(9, 10))


def gate_state(stances: Stances) -> str:
    """State of the weaker of the two critical gates."""
    return {-1: "challenged", 0: "unresolved", 1: "supported"}[min(stances[:2])]


def gate_bypass(isolated: dict[int, dict[Key, Stances]]) -> list[dict[str, Any]]:
    """List every recommendation that changes when one critical gate is bypassed and the rest is retained."""
    changes = []
    for seed in SEEDS:
        for (case, scenario), (technical, institutional, financial) in isolated[seed].items():
            original = policy((technical, institutional, financial))
            for gate, stances in (
                ("technical", (1, institutional, financial)),
                ("institutional", (technical, 1, financial)),
            ):
                if policy(stances) != original:
                    changes.append({
                        "case": case, "scenario": scenario, "seed": seed, "gate": gate,
                        "stances": [technical, institutional, financial],
                        "from": original, "to": policy(stances),
                    })
    return changes


def hold_on_unresolved_adoption(stances: Stances) -> str:
    label = policy(stances)
    return "HOLD" if label == "RECOMMEND_PILOT" else label


def pilot_on_challenged_adoption(stances: Stances) -> str:
    return "RECOMMEND_PILOT" if stances == (1, 1, -1) else policy(stances)


def equal_weight_sum(stances: Stances) -> str:
    total = sum(stances)
    if total == 3:
        return "RECOMMEND"
    if total >= 1:
        return "RECOMMEND_PILOT"
    return "HOLD" if total == 0 else "DO_NOT_RECOMMEND"


def alternative_rules(isolated: dict[int, dict[Key, Stances]]) -> dict[str, Any]:
    """Apply adoption-only alternatives and an equal-weight sum to the same recorded stances."""
    keys = sorted(isolated[42])
    outputs = [isolated[seed][key] for seed in SEEDS for key in keys]
    pairs = [(isolated[a][key], isolated[b][key]) for a, b in itertools.combinations(SEEDS, 2) for key in keys]
    result: dict[str, Any] = {}
    for rule in (policy, hold_on_unresolved_adoption, pilot_on_challenged_adoption, equal_weight_sum):
        advanced = [stances for stances in outputs if rule(stances) in ADVANCED]
        result["original" if rule is policy else rule.__name__] = {
            "seed_42_labels": Counter(rule(isolated[42][key]) for key in keys),
            "same_label_across_seeds": sum(rule(a) == rule(b) for a, b in pairs),
            "seed_pairs": len(pairs),
            "advanced": len(advanced),
            "advanced_by_gate_state": Counter(gate_state(stances) for stances in advanced),
            "outputs_changed_from_original": sum(rule(stances) != policy(stances) for stances in outputs),
        }
    different = [(a, b) for a, b in pairs if policy(a) != policy(b)]
    result["original"]["different_labels"] = {
        "gate_outcome_differs": sum(gate_state(a) != gate_state(b) for a, b in different),
        "adoption_only": sum(gate_state(a) == gate_state(b) for a, b in different),
    }
    return result


def stance_recurrence(isolated: dict[int, dict[Key, Stances]]) -> dict[str, Any]:
    """Distribution of a stance in one run, given the stance of the same scenario in another run."""
    views = {
        "both_critical_gates": lambda s: min(s[:2]),
        "technical": lambda s: s[0],
        "institutional": lambda s: s[1],
        "adoption": lambda s: s[2],
    }
    names = {1: "supported", 0: "unresolved", -1: "challenged"}
    result = {}
    for name, view in views.items():
        counts: dict[int, Counter] = defaultdict(Counter)
        for a, b in itertools.permutations(SEEDS, 2):
            for key in isolated[a]:
                counts[view(isolated[a][key])][view(isolated[b][key])] += 1
        result[name] = {
            names[value]: {
                "ordered_seed_pairs": sum(counts[value].values()),
                "other_run": {names[x]: counts[value][x] for x in (1, 0, -1)},
            }
            for value in counts
        }
    return result


def loss_ratio_region(steps: int = 60) -> dict[str, Any]:
    """Loss ratios for which the two-gate rule minimizes expected loss in all nine gate states.

    Both prerequisites are assessed independently with reliability r, and an unresolved assessment leaves
    its prerequisite at even odds. a, b and c are the losses of a wrongful advancement, a wrongful
    rejection and a hold. The closed-form region is compared with direct minimization on a grid.
    """
    region = {}
    for r in RELIABILITIES:
        holds = {1: r, 0: Fraction(1, 2), -1: 1 - r}
        c_over_a = 1 - r * r, 1 - r / 2
        c_over_b = max(r * (1 - r), (1 - r) / 2), Fraction(1, 4)
        for x, y in itertools.product(range(1, steps), repeat=2):
            u, v = Fraction(x, steps), Fraction(y, steps)
            optimal = True
            for technical, institutional in itertools.product((-1, 0, 1), repeat=2):
                p = holds[technical] * holds[institutional]
                loss = {"advance": (1 - p) / u, "reject": p / v, "hold": Fraction(1)}
                label = policy((technical, institutional, 1))
                action = {"DO_NOT_RECOMMEND": "reject", "HOLD": "hold"}.get(label, "advance")
                optimal &= loss[action] == min(loss.values())
            if optimal != (c_over_a[0] <= u <= c_over_a[1] and c_over_b[0] <= v <= c_over_b[1]):
                raise AssertionError(f"The closed-form region fails at r={r}, c/a={u}, c/b={v}")
        region[str(float(r))] = {
            "c_over_a": [float(x) for x in c_over_a],
            "c_over_b": [float(x) for x in c_over_b],
        }
    return region


def adoption_branch_check() -> int:
    """Compare the closed-form condition for the adoption branch with direct minimization of expected loss."""
    share, delay, checked = Fraction(1, 3), Fraction(1), 0  # share of the loss at risk in a pilot, cost of delay
    for r in RELIABILITIES:
        odds = r / (1 - r)
        for x, y in itertools.product(range(1, 80), repeat=2):
            u, v = Fraction(x, 16), Fraction(y, 16)  # (1 - share) a / delay and share a / (b - delay)
            a = u * delay / (1 - share)
            b = delay + share * a / v
            optimal = True
            for p, label in ((r, "full"), (Fraction(1, 2), "pilot"), (1 - r, "hold")):
                loss = {"full": (1 - p) * a, "pilot": (1 - p) * share * a + p * delay, "hold": p * b}
                optimal &= loss[label] == min(loss.values())
            if optimal != (1 <= u <= odds and 1 / odds <= v <= 1):
                raise AssertionError(f"The closed-form condition fails at r={r}, u={u}, v={v}")
            checked += 1
    return checked


def build_summary() -> dict[str, Any]:
    runs = load_runs(baseline_record_map(load_main_case_bundles(ROOT)))
    isolated = runs["isolated"]
    states = list(itertools.product((-1, 0, 1), repeat=3))
    return {
        "version": VERSION,
        "truth_table": {" ".join(map(str, stances)): policy(stances) for stances in states},
        "isolated_labels_by_seed": {
            seed: Counter(policy(stances) for stances in rows.values()) for seed, rows in isolated.items()
        },
        "recommendations_by_case_and_seed": {
            name: {f"{case}/{scenario}": [policy(runs[name][s][case, scenario]) for s in SEEDS]
                   for case, scenario in sorted(isolated[42])}
            for name in ("isolated", "policy_matched_joint")
        },
        "gate_bypass_changes": gate_bypass(isolated),
        "alternative_rules": alternative_rules(isolated),
        "stance_recurrence_between_seeds": stance_recurrence(isolated),
        "loss_ratio_region": loss_ratio_region(),
        "adoption_branch_grid_points_checked": adoption_branch_check(),
    }


if __name__ == "__main__":
    write_summary(OUTPUT, build_summary())
