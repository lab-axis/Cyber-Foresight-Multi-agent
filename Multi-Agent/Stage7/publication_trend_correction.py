"""Effect of the corrected publication counts on the critic, the recommendations and the lens stances.

The Crossref records of the frozen snapshot (E_33_*) also count works that do not name the technology: titles with only
one of its words, with a web address (HTTPS), or with IDs and IPs in another sense (IDS/IPS). This changes the counts of
four of the seven main cases. The experiment replaces only that record by a count of the works whose title contains the
term, and runs Stage 1 to 4 with either version at five seeds. The versions are compared as two groups of runs, because
the same seed does not reproduce the same random choices with another prompt.

Run from Multi-Agent:
  py -3 -m Stage7.publication_trend_correction --check
  py -3 -m Stage7.publication_trend_correction --run-critiques  # Stage 1 and 2, one-slot server
  py -3 -m Stage7.publication_trend_correction --run-lenses     # Stage 4, two-slot server
  py -3 -m Stage7.publication_trend_correction --report
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from Stage1.schema import CriticType
from Stage7 import forecast_link_counterfactual as earlier
from Stage7.case_cluster_statistics import policy, write_summary
from Stage7.condition_runs import (
    P1, RESULTS, ROOT, Arm, Design, Job, failed_attempts, freeze, lens_jobs, load_frozen, replay, run_critic,
    run_critique, run_jobs, stage0_input, stored_arm,
)
from Stage7.condition_statistics import condition_runs, holm, main_runs, permutation_test
from Stage7.loaders import load_case_bundle, load_json, sha256_json, sha256_text


OUTPUT = RESULTS / "publication_trend_correction"
COUNTS = ROOT / "Data_Preparation" / "Publication_Counts"
SEEDS = (42, 43, 44, 45, 46)
EARLIER_SEEDS = (42, 43, 44)
VERSIONS = {"CORRECTED": "CORRECTED_TREND", "ORIGINAL": "ORIGINAL_TREND"}  # version: variant name in Stage 4
ALPHA = 0.05
SNAPSHOT = "round2-corrected-pmt-trends-v1"  # source identifier shown to the critics
TERMS = {  # technology: file in Publication_Counts, wording in the record
    "ACCESS CONTROL": ("access_control", "'access control'"),
    "ANOMALY DETECTION": ("anomaly_detection", "'anomaly detection'"),
    "HTTPS": ("https", "'HTTPS' outside a web address"),
    "IDS/IPS": ("ids_ips", "'IDS' or 'IPS' in capitals"),
}


@dataclass(frozen=True)
class AffectedCase:
    case_id: str
    threat: str
    pmt: str


CASES = (
    AffectedCase("main__targeted_attack__access_control", "Targeted Attack", "ACCESS CONTROL"),
    AffectedCase("main__malware__anomaly_detection", "Malware", "ANOMALY DETECTION"),
    AffectedCase("main__session_hijacking__https", "Session Hijacking", "HTTPS"),
    AffectedCase("main__brute_force__ids_ips", "Brute Force Attack", "IDS/IPS"),
)
CASE_IDS = tuple(case.case_id for case in CASES)
DESIGN = Design("publication_trend_correction", tuple((name, P1) for name in VERSIONS.values()), SEEDS, CASE_IDS)


# Inputs ---------------------------------------------------------------------------------------------------------------
def read_counts(name: str) -> tuple[dict[int, int], float]:
    """Yearly number of works whose title contains the term, and the slope of these counts."""
    path = COUNTS / f"{name}.json"
    record = load_json(path)
    if record["sha256"] != sha256_json({k: v for k, v in record.items() if k != "sha256"}):
        raise ValueError(f"Publication count hash mismatch: {path}")
    return {int(year): n for year, n in record["phrase"]["annual_counts"].items()}, record["phrase"]["ols_slope"]


def _corrected_record(old: dict[str, Any], pmt: str) -> dict[str, Any]:
    """Rewrite only the counts and how they were obtained; the rest of the record stays word for word."""
    name, term = TERMS[pmt]
    counts, slope = read_counts(name)
    years = sorted(counts)
    text = (
        f"only works whose title contains the term {term} are counted; annual publication counts: "
        + ", ".join(f"{year}={counts[year]}" for year in years)
        + f"; OLS_slope={slope:.6f} works/year; first_to_last_delta={counts[years[-1]] - counts[years[0]]}; "
        f"total_results={sum(counts.values())}."
    )
    content, replaced = re.subn(r"annual publication counts: .*?total_results=\d+\.", lambda _: text, old["content"])
    if replaced != 1:
        raise ValueError(f"Unexpected form of the publication-trend record: {old['evidence_id']}")
    digest = sha256_text(content)
    return {**old, "evidence_id": f"E_33_{digest[:16].upper()}", "source_snapshot_id": SNAPSHOT, "content": content,
            "content_hash": digest, "source_locator": f"{old['source_locator']}:title-term"}


def trend_record(data: dict[str, Any]) -> dict[str, Any]:
    record, = (item for item in data["evidence_pack"]["evidence"] if item["evidence_type"] == "academic_publication_trend")
    return record


def correct(data: dict[str, Any], pmt: str) -> dict[str, Any]:
    """Replace the trend record of this technology in the evidence pack and in the prompt, at the same position."""
    pack, prompt = copy.deepcopy(data["evidence_pack"]), json.loads(data["forecast_data"])
    old = trend_record(data)
    new = _corrected_record(old, pmt)
    pack["evidence"][pack["evidence"].index(old)] = new
    pack["retrieval_metadata"] = json.loads(
        json.dumps(pack["retrieval_metadata"], ensure_ascii=False).replace(old["evidence_id"], new["evidence_id"]))
    shown = next(item for item in prompt["evidence"] if item["evidence_id"] == old["evidence_id"])
    shown.update({key: new[key] for key in shown if key in new})
    result = {**data, "evidence_pack": pack, "forecast_data": json.dumps(prompt, ensure_ascii=False, indent=2)}
    if old["evidence_id"] in json.dumps(result, ensure_ascii=False):
        raise ValueError(f"{pack['case_id']}: the previous record is still part of the input.")
    return result


def build_input(case: AffectedCase, version: str) -> dict[str, Any]:
    data = stage0_input(case.case_id, case.threat, case.pmt)
    if sha256_text(data["forecast_data"]) != load_case_bundle(ROOT, case.case_id).stage1["forecast_data_sha256"]:
        raise ValueError(f"{case.case_id}: the stored Stage 1 input is not reproduced.")
    return data if version == "ORIGINAL" else correct(data, case.pmt)


# Runs -----------------------------------------------------------------------------------------------------------------
def critic_path(case_id: str, version: str, seed: int) -> Path:
    return OUTPUT / "critic_records" / f"{case_id}__{version}__seed-{seed}.json"


def upstream_path(case_id: str, version: str, seed: int) -> Path:
    return OUTPUT / "upstream_records" / f"{case_id}__{version}__seed-{seed}.json"


def _critic_job(case: AffectedCase, version: str, seed: int) -> Job:
    def generate() -> list[dict[str, Any]]:
        data = build_input(case, version)
        return [{
            "experiment": DESIGN.experiment, "case_id": case.case_id, "pmt": case.pmt, "version": version, "seed": seed,
            "forecast_data_sha256": sha256_text(data["forecast_data"]), "trend_record": trend_record(data),
            "assessment": run_critic(data, CriticType.DEFENSE_ROBUSTNESS, seed=seed),
        }]

    return Job(f"critic {case.case_id} {version} seed {seed}", (critic_path(case.case_id, version, seed),), generate)


def _upstream_job(case: AffectedCase, version: str, seed: int) -> Job:
    def generate() -> list[dict[str, Any]]:
        from Pipeline.main import _case_config
        from Stage1.cases import MAIN_STAGE1_CASES

        data, critic = build_input(case, version), load_frozen(critic_path(case.case_id, version, seed))
        config = _case_config(next(item for item in MAIN_STAGE1_CASES if item.case_id == case.case_id))
        result = run_critique(data, config, seed=seed, defense=critic["assessment"],
                              workspace=OUTPUT / "upstream" / version / f"seed-{seed}")
        return [{
            "experiment": DESIGN.experiment, "case_id": case.case_id, "version": version, "seed": seed,
            "forecast_data_sha256": sha256_text(data["forecast_data"]), "stage0_config": config, "stage2_result": result,
        }]

    return Job(f"upstream {case.case_id} {version} seed {seed}", (upstream_path(case.case_id, version, seed),), generate)


def _jobs(make) -> list[Job]:
    return [make(case, version, seed) for seed in SEEDS for case in CASES for version in VERSIONS]


def decision_arm(case_id: str, variant: str, seed: int) -> Arm:
    """Decision objects of Stage 3 for one repetition of Stage 1 and 2."""
    from Stage3.builder import build_stage3_bundle
    from Stage3.context_builder import build_contextual_stage3_bundle

    version = next(key for key, name in VERSIONS.items() if name == variant)
    case = next(item for item in CASES if item.case_id == case_id)
    upstream = load_frozen(upstream_path(case_id, version, seed))
    if upstream is None:
        raise SystemExit(f"Run --run-critiques first: {case_id} {version} seed {seed}")
    path = OUTPUT / "decision_objects" / f"{case_id}__{version}__seed-{seed}.json"
    stored = load_frozen(path)
    if stored is None:
        pack = build_input(case, version)["evidence_pack"]
        base = build_stage3_bundle(evidence_pack=pack, stage0_config=upstream["stage0_config"],
                                   stage2_result=upstream["stage2_result"]).model_dump(mode="json")
        bundle = build_contextual_stage3_bundle(
            project_root=ROOT, evidence_pack=pack, base_stage3_bundle=base, base_stage3_input_fingerprint=sha256_json(base))
        stored = freeze(path, {
            "case_id": case_id, "version": version, "seed": seed, "upstream_sha256": upstream["sha256"],
            "contextual_decision_objects": [item.model_dump(mode="json") for item in bundle.contextual_decision_objects],
        })
    if stored["upstream_sha256"] != upstream["sha256"]:
        raise ValueError(f"The stored object belongs to another upstream result: {path}")
    return stored_arm(case_id, stored)


def check() -> None:
    for case in CASES:
        for version in VERSIONS:
            data = build_input(case, version)
            digest = sha256_text(data["forecast_data"])
            for path in (own(case.case_id, version, seed) for own in (critic_path, upstream_path) for seed in SEEDS):
                if load_frozen(path)["forecast_data_sha256"] != digest:
                    raise ValueError(f"The input of a stored run is not reproduced: {path}")
        print(f"{case.threat} - {case.pmt}: corrected counts {read_counts(TERMS[case.pmt][0])[0]}")
    print(f"Inputs reproduced; {replay(lens_jobs(DESIGN, decision_arm))} stored recommendations reproduced.")


# Report ---------------------------------------------------------------------------------------------------------------
def _earlier_run(case_id: str, seed: int) -> dict[str, Any]:
    """Earlier repetition of Stage 1 to 6 with the original record, shown for reference."""
    return earlier._load_frozen(earlier._record_path(case_id, "original", seed))


def _most_frequent(values: list[Any]) -> set[Any]:
    counts = Counter(values)
    return {value for value, n in counts.items() if n == max(counts.values())}


def verdicts(p_values: dict[str, float], groups: dict[str, tuple[list[Any], list[Any]]]) -> dict[str, dict[str, Any]]:
    """"changed": Holm-adjusted p below ALPHA; "tendency": another most frequent output, or a different tie;
    "no detectable difference": neither, which is not evidence that nothing changed."""
    adjusted = holm(p_values)
    return {case: {
        "exact_p": p_values[case], "exact_p_holm": adjusted[case],
        "verdict": "changed" if adjusted[case] < ALPHA
        else "tendency" if _most_frequent(first) != _most_frequent(second) else "no detectable difference",
    } for case, (first, second) in groups.items()}


def _critic_comparison() -> dict[str, dict[str, Any]]:
    stances = {case: {version: [load_frozen(critic_path(case, version, seed))["assessment"]["stance"] for seed in SEEDS]
                      for version in VERSIONS} for case in CASE_IDS}
    groups = {case: (own["ORIGINAL"], own["CORRECTED"]) for case, own in stances.items()}
    as_runs = lambda case, values: [{case: {"critic": (value,) * 3}} for value in values]
    tests = verdicts({case: permutation_test(as_runs(case, x), as_runs(case, y), [case], "stance")["exact_p"]
                      for case, (x, y) in groups.items()}, groups)
    return {case: {"earlier_runs": [_earlier_run(case, seed)["stage1"]["defense"]["stance"] for seed in EARLIER_SEEDS],
                   "original": x, "corrected": y, **tests[case]} for case, (x, y) in groups.items()}


def _downstream_comparison() -> dict[str, Any]:
    runs = {version: condition_runs(DESIGN, variant) for version, variant in VERSIONS.items()}
    first, second = list(runs["ORIGINAL"].values()), list(runs["CORRECTED"].values())
    groups = {case: tuple([policy(v) for run in group for v in run[case].values()] for group in (first, second))
              for case in CASE_IDS}
    tests = verdicts({case: permutation_test(first, second, [case], "recommendation")["exact_p"] for case in CASE_IDS}, groups)
    return {
        "all_cases": {name: permutation_test(first, second, list(CASE_IDS), name) for name in ("recommendation", "stance")},
        "by_case": {case: {
            "recommendations_earlier_runs": {
                seed: {scenario[:2]: item["recommendation"]
                       for scenario, item in sorted(_earlier_run(case, seed)["decisions"].items())} for seed in EARLIER_SEEDS},
            "recommendations": {version: {seed: {s[:2]: policy(v) for s, v in sorted(run[case].items())}
                                          for seed, run in own.items()} for version, own in runs.items()},
            "lens_stances": {version: {seed: {s[:2]: v for s, v in sorted(run[case].items())}
                                       for seed, run in own.items()} for version, own in runs.items()},
            **tests[case],
        } for case in CASE_IDS},
    }


def build_summary() -> dict[str, Any]:
    unchanged = [case for case in main_runs()[42] if case not in CASE_IDS]
    isolated, context_free = (list(main_runs(name).values()) for name in ("isolated", "context_free"))
    return {
        "publication_counts": {case.pmt: dict(zip(("annual_counts", "ols_slope"), read_counts(TERMS[case.pmt][0])))
                               for case in CASES},
        "defense_critic": _critic_comparison(),
        "stage4": _downstream_comparison(),
        "context_free_path_in_cases_with_unchanged_counts": {
            name: permutation_test(isolated, context_free, unchanged, name) for name in ("recommendation", "stance")},
        "failed_attempts": failed_attempts(OUTPUT),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Rebuild the inputs and the stored results without inference")
    mode.add_argument("--run-critiques", action="store_true", help="Run missing Stage 1 and 2 runs (one-slot server)")
    mode.add_argument("--run-lenses", action="store_true", help="Run missing Stage 4 runs (two-slot server)")
    mode.add_argument("--report", action="store_true", help="Summarize the stored runs without inference")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.run_critiques:
        if run_jobs(OUTPUT, _jobs(_critic_job), slots=1) or run_jobs(OUTPUT, _jobs(_upstream_job), slots=1):
            raise SystemExit(1)
    elif args.run_lenses:
        raise SystemExit(run_jobs(OUTPUT, lens_jobs(DESIGN, decision_arm), slots=2))
    else:
        write_summary(OUTPUT / "summary.json", build_summary())


if __name__ == "__main__":
    main()
