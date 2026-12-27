"""Statistics of the Stage 7 experiments that compare two conditions over repeated runs.

The KR, EU and US scenarios of a case share their inputs, so the case is the unit of analysis. The tests are exact:
within-case permutations of the runs, and sign flips of the differences between cases.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Iterable
from statistics import mean
from typing import Any

from Stage1.cases import MAIN_STAGE1_CASES
from Stage7.case_cluster_statistics import load_runs, policy
from Stage7.condition_runs import ROOT, Design, load_frozen
from Stage7.loaders import load_main_case_bundles
from Stage7.variants import LENSES, baseline_record_map


LABELS = ("RECOMMEND", "RECOMMEND_PILOT", "HOLD", "DO_NOT_RECOMMEND")
MAIN_CASES = tuple(case.case_id for case in MAIN_STAGE1_CASES)
Run = dict[str, dict[str, tuple[int, int, int]]]  # case -> scenario -> stances of the three lenses


def _by_case(rows: Iterable[tuple[tuple[str, str], tuple[int, int, int]]]) -> Run:
    result: Run = {}
    for (case, scenario), stances in rows:
        result.setdefault(case, {})[scenario] = tuple(stances)
    return result


def condition_runs(design: Design, variant: str) -> dict[int, Run]:
    """Seed -> run for one variant of a finished experiment."""
    runs: dict[int, Run] = {seed: {} for seed in design.seeds}
    for seed, case in itertools.product(design.seeds, design.cases):
        path = design.path(case, variant, seed)
        stored = load_frozen(path)
        if stored is None:
            raise SystemExit(f"Missing run: {path}")
        rows = []
        for record in stored["records"]:
            stances = tuple(record["stance_by_lens"][lens] for lens in LENSES)
            if policy(stances) != record["recommendation"]:
                raise ValueError(f"Recommendation mismatch: {path}")
            rows.append(((record["case_id"], record["scenario_id"]), stances))
        runs[seed].update(_by_case(rows))
    return runs


def main_runs(condition: str = "isolated") -> dict[int, Run]:
    """Stored runs of the seven main cases at seeds 42, 43 and 44."""
    stored = load_runs(baseline_record_map(load_main_case_bundles(ROOT)))[condition]
    return {seed: _by_case(rows.items()) for seed, rows in stored.items()}


def permutation_test(first: list[Run], second: list[Run], cases: list[str], measure: str) -> dict[str, Any]:
    """Do two conditions agree less with each other than their own repeated runs do?

    Generalizes case_cluster_statistics.permutation_test to any number of runs. All divisions of the runs of a case
    into groups of the same sizes are equally likely under the null; the cases are combined by convolution.
    """
    a, b = len(first), len(second)
    pairs = [math.comb(a, 2), math.comb(b, 2), a * b]
    scale = math.lcm(*pairs)
    units = 3 if measure == "stance" else 1
    observed, null, detail = {}, {}, {}
    for case in cases:
        runs = [run[case] for run in (*first, *second)]
        scenarios = sorted(runs[0])
        if any(sorted(run) != scenarios for run in runs):
            raise ValueError(f"The scenarios differ: {case}")

        def matches(x: int, y: int) -> int:
            if measure == "stance":
                return sum(p == q for s in scenarios for p, q in zip(runs[x][s], runs[y][s], strict=True))
            return sum(policy(runs[x][s]) == policy(runs[y][s]) for s in scenarios)

        table = {(x, y): matches(x, y) for x, y in itertools.combinations(range(a + b), 2)}

        def parts(group: tuple[int, ...]) -> tuple[int, int, int]:
            inside = set(group)
            within = [0, 0, 0]
            for (x, y), value in table.items():
                within[0 if x in inside and y in inside else 2 if (x in inside) != (y in inside) else 1] += value
            return tuple(within)

        def statistic(p: tuple[int, int, int]) -> int:
            return p[0] * scale // pairs[0] + p[1] * scale // pairs[1] - 2 * p[2] * scale // pairs[2]

        own = parts(tuple(range(a)))
        size = len(scenarios) * units
        detail[case] = [own[i] / pairs[i] / size for i in range(3)]
        observed[case] = statistic(own)
        null[case] = Counter(statistic(parts(group)) for group in itertools.combinations(range(a + b), a))

    def p_value(chosen: list[str]) -> float:
        combined = Counter({0: 1})
        for case in chosen:
            following: Counter[int] = Counter()
            for (value, n), (step, m) in itertools.product(combined.items(), null[case].items()):
                following[value + step] += n * m
            combined = following
        total = sum(observed[case] for case in chosen)
        return sum(n for value, n in combined.items() if value >= total) / math.comb(a + b, a) ** len(chosen)

    return {
        "runs_per_case": [a, b], "cases": len(cases),
        "agreement_within_first": mean(row[0] for row in detail.values()),
        "agreement_within_second": mean(row[1] for row in detail.values()),
        "agreement_between": mean(row[2] for row in detail.values()),
        "exact_p": p_value(cases),
        "exact_p_one_case_omitted": {c: p_value([x for x in cases if x != c]) for c in cases} if len(cases) > 1 else {},
        "by_case": {case: dict(zip(("within_first", "within_second", "between"), row)) for case, row in detail.items()},
    }


def sign_flip(differences: list[float]) -> float:
    """Exact two-sided p value for a mean difference of zero between paired cases."""
    totals = [abs(sum(s * d for s, d in zip(signs, differences)))
              for signs in itertools.product((1, -1), repeat=len(differences))]
    return sum(total >= abs(sum(differences)) - 1e-12 for total in totals) / len(totals)


def holm(values: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p values."""
    adjusted, highest = {}, 0.0
    for rank, (name, p) in enumerate(sorted(values.items(), key=lambda item: item[1])):
        highest = max(highest, min(1.0, p * (len(values) - rank)))
        adjusted[name] = highest
    return adjusted


def profile(runs: dict[int, Run], cases: Iterable[str]) -> dict[str, Any]:
    """Outputs of one condition and their agreement between seeds."""
    cases, runs = list(cases), list(runs.values())
    outputs = [stances for run in runs for case in cases for stances in run[case].values()]
    same = lambda x, y, case: mean(policy(x[case][s]) == policy(y[case][s]) for s in x[case])
    return {
        "outputs": len(outputs),
        "labels": {label: sum(policy(item) == label for item in outputs) for label in LABELS},
        "mean_stance": {lens: mean(item[i] for item in outputs) for i, lens in enumerate(LENSES)},
        "recommendation_agreement_between_seeds": mean(
            same(x, y, case) for x, y in itertools.combinations(runs, 2) for case in cases
        ),
        "labels_by_case": {
            case: dict(Counter(policy(stances) for run in runs for stances in run[case].values())) for case in cases
        },
    }


def compare(first: dict[int, Run], second: dict[int, Run], cases: Iterable[str]) -> dict[str, Any]:
    """Compare two conditions over the seeds that both have."""
    cases, seeds = list(cases), sorted(set(first) & set(second))
    x, y = [first[seed] for seed in seeds], [second[seed] for seed in seeds]
    other_than_hold = lambda runs, case: mean(policy(s) != "HOLD" for run in runs for s in run[case].values())
    stance = lambda runs, case, i: mean(s[i] for run in runs for s in run[case].values())
    differences = [other_than_hold(y, case) - other_than_hold(x, case) for case in cases]
    changed = {lens: [stance(y, case, i) - stance(x, case, i) for case in cases] for i, lens in enumerate(LENSES)}
    lens_p = {lens: sign_flip(values) for lens, values in changed.items()}
    return {
        "seeds": seeds, "cases": cases,
        "first": profile({s: first[s] for s in seeds}, cases), "second": profile({s: second[s] for s in seeds}, cases),
        "recommendation": permutation_test(x, y, cases, "recommendation"),
        "stance": permutation_test(x, y, cases, "stance"),
        "share_other_than_hold": {
            "difference_by_case": dict(zip(cases, differences)), "sign_flip_p": sign_flip(differences),
        },
        "mean_stance_difference_by_lens": {
            lens: {"mean": mean(values), "by_case": dict(zip(cases, values)), "sign_flip_p": lens_p[lens],
                   "sign_flip_p_holm": holm(lens_p)[lens]}
            for lens, values in changed.items()
        },
    }
