"""Case-level statistics of the stored condition comparisons (no inference).

The KR, EU and US scenarios of a case share their inputs, so the case is the unit of analysis. For the
comparisons at seed 42 this module omits one case at a time and enumerates the case bootstrap exactly.
For the conditions that were run with three seeds it also tests, by exact permutation of the six runs
within each case, whether two conditions agree less than repeated runs of one condition do.

Run from Multi-Agent:
  py -3 -m Stage7.case_cluster_statistics
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, median, stdev
from types import SimpleNamespace
from typing import Any

from Stage6.builder import _decision_recommendation
from Stage7.loaders import load_json, load_main_case_bundles, sha256_json
from Stage7.metrics import cluster_bootstrap_mean_ci
from Stage7.schema import VariantResultRecord
from Stage7.variants import LENSES, baseline_record_map, compare_variant_to_baseline


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "Multi-Agent" / "Results" / "Stage7"
OUTPUT = RESULTS / "case_cluster_statistics" / "summary.json"
VERSION = "case-cluster-statistics-v1"
SEEDS = (42, 43, 44)
T_975 = {2: 4.302652729911275, 6: 2.4469118511449692}  # Student t quantiles for three and seven cases
METRICS = {
    "stance_agreement_mean": "stance_agreement",
    "evidence_id_overlap_mean": "evidence_overlap",
    "claim_direction_overlap_mean": "claim_direction_overlap",
    "recommendation_consistency_rate": "recommendation_consistent",
    "d_lens_abs_delta_median": "d_lens_abs_delta",
}

Key = tuple[str, str]  # case, scenario
Stances = tuple[int, int, int]


def policy(stances: Stances) -> str:
    """Apply the Stage 6 decision policy to one (technical, institutional, financial) stance tuple."""
    lenses = {lens: SimpleNamespace(stance=value) for lens, value in zip(LENSES, stances, strict=True)}
    return _decision_recommendation(evaluation=SimpleNamespace(**lenses))[0].value


def _stances(record: VariantResultRecord) -> Stances:
    return tuple(record.stance_by_lens[lens] for lens in LENSES)


def _variant_records(path: Path, baseline: dict[Key, VariantResultRecord]) -> dict[Key, VariantResultRecord]:
    """Load one stored variant file and check its hash, its source artifacts and its recommendations."""
    raw = load_json(path)
    if raw["payload_sha256"] != sha256_json({k: v for k, v in raw.items() if k != "payload_sha256"}):
        raise ValueError(f"Result hash mismatch: {path}")
    records: dict[Key, VariantResultRecord] = {}
    for row in raw["records"]:
        record = VariantResultRecord.model_validate(row)
        key = (record.case_id, record.scenario_id)
        if key not in baseline or key in records:
            raise ValueError(f"Unexpected or duplicate scenario {key}: {path}")
        source = baseline[key].provenance["stage6_artifact_sha256"]
        if record.provenance["source_stage6_artifact_sha256"] != source:
            raise ValueError(f"Source artifact mismatch for {key}: {path}")
        if policy(_stances(record)) != record.recommendation:
            raise ValueError(f"Recommendation mismatch for {key}: {path}")
        records[key] = record
    return records


def load_runs(baseline: dict[Key, VariantResultRecord]) -> dict[str, dict[int, dict[Key, Stances]]]:
    """Return the recorded stances of the four conditions that were run with seeds 42, 43 and 44."""
    variants = RESULTS / "variants"
    repeated = variants / "B_SEED_ROBUSTNESS"
    context_free = RESULTS / "context_path_seed_robustness" / "variants" / "CONTEXT_PATH_SEED_ROBUSTNESS"
    files = {
        "joint": {
            42: variants / "B_STAGE4_ARCHITECTURE_BASELINE" / "SINGLE_AGENT_BASELINE.json",
            **{s: repeated / f"JOINT_SINGLE_AGENT__repeat-{s}.json" for s in SEEDS[1:]},
        },
        "context_free": {
            42: variants / "C2_CONTEXTUALIZED_PATH_COMPARISON" / "CONTEXT_FREE_STAGE4_V1.json",
            **{s: context_free / f"CONTEXT_FREE_STAGE4_V1__repeat-{s}.json" for s in SEEDS[1:]},
        },
    }
    runs = {
        "isolated": {
            42: baseline,
            **{s: _variant_records(repeated / f"ISOLATED_LENSES__repeat-{s}.json", baseline) for s in SEEDS[1:]},
        },
        **{name: {s: _variant_records(p, baseline) for s, p in paths.items()} for name, paths in files.items()},
    }
    stances = {
        name: {seed: {key: _stances(record) for key, record in rows.items()} for seed, rows in by_seed.items()}
        for name, by_seed in runs.items()
    }

    controls = load_json(RESULTS / "decision_evidence_controls" / "summary_seeds_42_43_44.json")
    if controls["sha256"] != sha256_json({k: v for k, v in controls.items() if k != "sha256"}):
        raise ValueError("Result hash mismatch: decision_evidence_controls")
    matched: dict[int, dict[Key, Stances]] = {seed: {} for seed in SEEDS}
    for row in controls["policy_matched_comparisons"]:
        for seed in SEEDS:
            saved = row["policy_matched_by_seed"][str(seed)]
            values = tuple(saved["stances"][lens] for lens in LENSES)
            if policy(values) != saved["recommendation"]:
                raise ValueError(f"Recommendation mismatch in the policy-matched control: {row['case_id']}")
            matched[seed][row["case_id"], row["scenario_id"]] = values
    stances["policy_matched_joint"] = matched

    if any(set(rows) != set(baseline) for by_seed in stances.values() for rows in by_seed.values()):
        raise ValueError("A stored run does not cover all 21 scenarios")
    return stances


def exact_case_bootstrap(values: list[float], cluster_ids: list[str], aggregate=mean) -> dict[str, Any]:
    """Enumerate all equally likely case resamples, grouped by how often each case is drawn."""
    groups: dict[str, list[float]] = defaultdict(list)
    for value, case in zip(values, cluster_ids, strict=True):
        groups[case].append(value)
    rows = list(groups.values())
    totals = [(sum(group), len(group)) for group in rows]
    size = len(rows)
    draws = []
    for indices in itertools.combinations_with_replacement(range(size), size):
        weight = math.factorial(size) // math.prod(math.factorial(n) for n in Counter(indices).values())
        if aggregate is median:
            value = median(x for i in indices for x in rows[i])
        else:
            value = sum(totals[i][0] for i in indices) / sum(totals[i][1] for i in indices)
        draws.append((value, weight))

    budget = size**size
    if sum(weight for _, weight in draws) != budget:
        raise AssertionError("The enumerated weights do not cover all ordered draws")
    cutoffs = [(budget * numerator + 39) // 40 for numerator in (1, 39)]  # 2.5% and 97.5%
    bounds, cumulative = [], 0
    for value, weight in sorted(draws):
        cumulative += weight
        while cutoffs and cumulative >= cutoffs[0]:
            cutoffs.pop(0)
            bounds.append(value)
    return {
        "case_multiplicity_vectors": len(draws),
        "equal_probability_ordered_draws": budget,
        "percentile_interval": bounds,
    }


def seed_42_comparisons(baseline: dict[Key, VariantResultRecord]) -> dict[str, Any]:
    """Agreement with the main run, with one case omitted at a time and with the exact case bootstrap."""
    variants = RESULTS / "variants"
    groups = {
        "prompt": sorted((variants / "A1_PROMPT_PARAPHRASE").glob("*.json")),
        "architecture": [variants / "B_STAGE4_ARCHITECTURE_BASELINE" / "SINGLE_AGENT_BASELINE.json"],
        "context_path": [variants / "C2_CONTEXTUALIZED_PATH_COMPARISON" / "CONTEXT_FREE_STAGE4_V1.json"],
    }
    result = {}
    for group, paths in groups.items():
        rows = [
            compare_variant_to_baseline(record, baseline[key])
            for path in paths
            for key, record in _variant_records(path, baseline).items()
        ]
        ids = [row["case_id"] for row in rows]
        cases = sorted(set(ids))
        metrics = {}
        for name, field in METRICS.items():
            values = [float(row[field]) for row in rows]
            aggregate = median if name.endswith("_median") else mean
            omitted = {c: aggregate([v for v, i in zip(values, ids) if i != c]) for c in cases}
            metrics[name] = {
                "value": aggregate(values),
                "cluster_bootstrap": cluster_bootstrap_mean_ci(values, ids) if aggregate is mean else None,
                "exact_case_bootstrap": exact_case_bootstrap(values, ids, aggregate),
                "case_means": {c: mean(v for v, i in zip(values, ids) if i == c) for c in cases}
                if aggregate is mean else None,
                "one_case_omitted": omitted,
                "one_case_omitted_range": [min(omitted.values()), max(omitted.values())],
            }
        result[group] = {"rows": len(rows), "cases": len(cases), "metrics": metrics}
    return result


def seed_matched_agreement(runs: dict[str, dict[int, dict[Key, Stances]]]) -> dict[str, Any]:
    """Compare recommendation agreement between conditions with agreement between seeds, case by case."""
    isolated = runs["isolated"]
    cases = sorted({case for case, _ in isolated[42]})
    pairs = {
        "repeat": [(isolated[a], isolated[b]) for a, b in itertools.combinations(SEEDS, 2)],
        "architecture": [(isolated[s], runs["joint"][s]) for s in SEEDS],
        "context_path": [(isolated[s], runs["context_free"][s]) for s in SEEDS],
    }
    counts = {
        axis: {
            case: [sum(policy(a[k]) == policy(b[k]) for k in a if k[0] == case) for a, b in conditions]
            for case in cases
        }
        for axis, conditions in pairs.items()
    }
    contrasts = {}
    for axis in ("architecture", "context_path"):
        delta = [sum(counts[axis][c]) - sum(counts["repeat"][c]) for c in cases]
        contrasts[axis] = {
            "case_match_differences_out_of_nine": dict(zip(cases, delta)),
            "mean_difference": sum(delta) / 63,
            "one_case_omitted": {c: (sum(delta) - x) / 54 for c, x in zip(cases, delta)},
            "exact_case_bootstrap": exact_case_bootstrap([x / 9 for x in delta], cases),
        }
    return {"matching_scenarios_out_of_three": counts, "difference_from_repeated_runs": contrasts}


def permutation_test(
    first: dict[int, dict[Key, Stances]], second: dict[int, dict[Key, Stances]]
) -> dict[str, Any]:
    """Exact within-case permutation of the six runs of two conditions, combined over the cases.

    The statistic adds the agreement within the two conditions and subtracts twice the agreement between
    them. Without a condition effect the 20 divisions of the six runs of a case are equally likely, and
    their distributions are combined over the cases by convolution.
    """
    cases = sorted({case for case, _ in first[42]})
    scenarios = sorted({scenario for _, scenario in first[42]})
    measures = {
        "stance": lambda a, b: Fraction(sum(x == y for x, y in zip(a, b)), len(LENSES)),
        "recommendation": lambda a, b: Fraction(int(policy(a) == policy(b))),
    }

    def agreement(a, b, case, measure):
        return sum(measure(a[case, s], b[case, s]) for s in scenarios) / len(scenarios)

    def components(group, other, case, measure):
        within = [
            sum(agreement(a, b, case, measure) for a, b in itertools.combinations(runs, 2)) / 3
            for runs in (group, other)
        ]
        between = sum(agreement(a, b, case, measure) for a in group for b in other) / 9
        return (*within, between, sum(within) - 2 * between)

    result = {}
    for name, measure in measures.items():
        observed, null = {}, {}
        for case in cases:
            six = [first[s] for s in SEEDS] + [second[s] for s in SEEDS]
            observed[case] = components(six[:3], six[3:], case, measure)
            null[case] = Counter()
            for index in itertools.combinations(range(6), 3):
                group = [six[i] for i in index]
                other = [six[i] for i in range(6) if i not in index]
                null[case][components(group, other, case, measure)[3]] += Fraction(1, 20)

        def p_value(chosen):
            combined = {Fraction(0): Fraction(1)}
            for case in chosen:
                following = defaultdict(Fraction)
                for (value, p), (step, q) in itertools.product(combined.items(), null[case].items()):
                    following[value + step] += p * q
                combined = following
            total = sum(observed[case][3] for case in chosen)
            return float(sum(p for value, p in combined.items() if value >= total))

        matched = [
            float(sum(agreement(first[s], second[s], case, measure) for s in SEEDS) / len(SEEDS)) for case in cases
        ]
        half = T_975[len(cases) - 1] * stdev(matched) / math.sqrt(len(cases))
        result[name] = {
            "within_first": float(mean(row[0] for row in observed.values())),
            "within_second": float(mean(row[1] for row in observed.values())),
            "between": float(mean(row[2] for row in observed.values())),
            "excess": float(mean(row[3] for row in observed.values())),
            "exact_p": p_value(cases),
            "exact_p_one_case_omitted": {c: p_value([x for x in cases if x != c]) for c in cases},
            "matched_seed_case_means": dict(zip(cases, matched)),
            "sd_between_cases": stdev(matched),
            "student_t_95": [mean(matched) - half, mean(matched) + half],
        }
    return result


def condition_profile(by_seed: dict[int, dict[Key, Stances]]) -> dict[str, Any]:
    outputs = [stances for rows in by_seed.values() for stances in rows.values()]
    return {
        "recommendation_labels": Counter(policy(stances) for stances in outputs),
        "neutral_stances_of_189": sum(value == 0 for stances in outputs for value in stances),
    }


def share_of_hold_test(first: dict[int, dict[Key, Stances]], second: dict[int, dict[Key, Stances]]) -> float:
    """Exact sign-flip test over cases of the difference in the share of recommendations other than HOLD."""
    cases = sorted({case for case, _ in first[42]})
    count = lambda runs, case: sum(
        policy(stances) != "HOLD" for rows in runs.values() for key, stances in rows.items() if key[0] == case
    )
    differences = [count(first, case) - count(second, case) for case in cases]
    totals = [sum(s * x for s, x in zip(signs, differences)) for signs in itertools.product((1, -1), repeat=len(cases))]
    return sum(abs(total) >= abs(sum(differences)) for total in totals) / len(totals)


def build_summary() -> dict[str, Any]:
    baseline = baseline_record_map(load_main_case_bundles(ROOT))
    runs = load_runs(baseline)
    isolated = runs["isolated"]
    others = ("joint", "policy_matched_joint", "context_free")
    return {
        "version": VERSION,
        "unit_of_analysis": "Threat-PMT case; its KR, EU and US scenarios stay together",
        "seed_42_comparisons": seed_42_comparisons(baseline),
        "seed_matched_recommendation_agreement": seed_matched_agreement(runs),
        "permutation_tests": {
            **{f"isolated_vs_{name}": permutation_test(isolated, runs[name]) for name in others},
            "joint_vs_policy_matched_joint": permutation_test(runs["joint"], runs["policy_matched_joint"]),
        },
        "sign_flip_p_share_other_than_hold": {name: share_of_hold_test(isolated, runs[name]) for name in others},
        "conditions": {name: condition_profile(by_seed) for name, by_seed in runs.items()},
        "isolated_agreement_between_seeds_by_lens": {
            lens: mean(
                float(isolated[a][key][i] == isolated[b][key][i])
                for a, b in itertools.combinations(SEEDS, 2)
                for key in isolated[42]
            )
            for i, lens in enumerate(LENSES)
        },
    }


def rounded(value: Any) -> Any:
    """Keep ten significant digits, so that a rerun on another platform writes the same file."""
    if isinstance(value, float):
        return float(f"{value:.10g}")
    if isinstance(value, dict):
        return {str(key): rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item) for item in value]
    return value


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(rounded(summary), indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {path}")


if __name__ == "__main__":
    write_summary(OUTPUT, build_summary())
