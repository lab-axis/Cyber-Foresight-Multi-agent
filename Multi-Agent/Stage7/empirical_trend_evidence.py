"""Stage 1 Attack critic with and without an external empirical record of the same modality as the forecast.

Both conditions receive the same case. WITH_RECORD adds one external record that reports how counts of the same
modality changed over time: incidents (NoI) or publications (NoP). Records are used whichever way they point. Only the
critic runs. Technologies with a corrected publication count use the corrected record in both conditions.

Run from Multi-Agent:
  py -3 -m Stage7.empirical_trend_evidence --check
  py -3 -m Stage7.empirical_trend_evidence --run     # one-slot server
  py -3 -m Stage7.empirical_trend_evidence --report
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import mean
from typing import Any

from Stage1.schema import CriticType, validate_critic_assessment
from Stage7.case_cluster_statistics import write_summary
from Stage7.condition_runs import (
    CUTOFF, RESULTS, ROOT, SNAPSHOT_ID, Job, failed_attempts, load_frozen, run_critic, run_jobs, stage0_input,
)
from Stage7.condition_statistics import sign_flip
from Stage7.loaders import load_json, sha256_text
from Stage7.publication_trend_correction import TERMS, correct, read_counts


OUTPUT = RESULTS / "empirical_trend_evidence"
INCIDENT_COUNTS = OUTPUT / "incident_counts.json"
SEEDS = (42, 43, 44)
CONDITIONS = ("ORIGINAL", "WITH_RECORD")
YEARS = (2021, 2022, 2023, 2024)
SNAPSHOT = "round2-threat-trends-v1"  # source identifier shown to the critic


@dataclass(frozen=True)
class TrendCase:
    case_id: str
    threat: str
    pmt: str
    modality: str


CASES = (
    TrendCase("main__malware__anomaly_detection", "Malware", "ANOMALY DETECTION", "NoI"),
    TrendCase("main__ransomware__cryptography", "Ransomware", "CRYPTOGRAPHY", "NoI"),
    TrendCase("main__ddos__nlp_llm", "DDoS", "NLP/LLM", "NoI"),
    TrendCase("ext__phishing__nlp_llm", "Phishing", "NLP/LLM", "NoI"),
    TrendCase("ext__vulnerability__ids_ips", "Vulnerability", "IDS/IPS", "NoI"),
    TrendCase("main__session_hijacking__https", "Session Hijacking", "HTTPS", "NoP"),
    TrendCase("main__insider_threat__cryptography", "Insider Threat", "CRYPTOGRAPHY", "NoP"),
    TrendCase("ext__dns_spoofing__cryptography", "DNS Spoofing", "CRYPTOGRAPHY", "NoP"),
)


# Records --------------------------------------------------------------------------------------------------------------
def _record(*, prefix: str, content: str, **fields: Any) -> dict[str, Any]:
    content = " ".join(content.split())
    digest = sha256_text(content)
    record = {
        "evidence_id": f"E_{prefix}_{digest[:16].upper()}", "source_registry_id": prefix, "evidence_chain_id": None,
        "source_snapshot_id": SNAPSHOT, "retrieval_role": "neutral_candidate", "pmt_ids": [],
        "content": content, "content_hash": digest, **fields,
    }
    if max(date.fromisoformat(record[key]) for key in ("publication_date", "available_at")) > date.fromisoformat(CUTOFF):
        raise ValueError(f"{record['source']}: published after {CUTOFF}.")
    return record


def _incident_record(entry: dict[str, Any], threat_id: str) -> dict[str, Any]:
    if entry.get("snapshot_evidence_id"):  # already part of the frozen Stage 0 snapshot
        path = ROOT / "Multi-Agent/Results/Stage0/Evidence/snapshots" / SNAPSHOT_ID / "records.jsonl"
        with path.open(encoding="utf-8") as stream:
            found = [json.loads(line) for line in stream if entry["snapshot_evidence_id"] in line]
        record = next(row for row in found if row["evidence_id"] == entry["snapshot_evidence_id"])
        if threat_id not in record["threat_ids"]:
            raise ValueError(f"{entry['snapshot_evidence_id']} is not tagged with {threat_id}.")
        return record
    return _record(
        prefix=entry["registry_id"], content=entry["content"], source=entry["source"], source_family="B",
        publication_date=entry["publication_date"], evidence_date=entry.get("evidence_date"),
        available_at=entry["publication_date"], source_document_id=entry["source_document_id"],
        source_locator=entry["source_locator"], evidence_type="annual_report_count",
        allowed_claim_types=["observed_threat_pattern", "directional_threat_trend"],
        prohibited_claim_types=["exact_future_probability", "attack_magnitude", "attack_severity"],
        threat_ids=[threat_id],
    )


def direction(counts: list[int]) -> str:
    """A direction is given only when the yearly changes never go both ways."""
    changes = [later - earlier for earlier, later in zip(counts, counts[1:])]
    if min(changes) < 0 < max(changes):
        return "mixed"
    return "increasing" if max(changes) > 0 else "decreasing" if min(changes) < 0 else "flat"


def _publication_record(case: TrendCase, threat_id: str) -> tuple[dict[str, Any], str]:
    counts, slope = read_counts(case.threat.lower().replace(" ", "_"))
    record = _record(
        prefix="R2P", source="Crossref Cutoff-Constrained Threat Publication Trend", source_family="H",
        content=(
            f"Crossref cutoff-constrained threat publication trend. Threat={case.threat}; annual counts of security "
            "works whose title contains the threat term: " + ", ".join(f"{y}={counts[y]}" for y in YEARS)
            + f"; OLS_slope={slope:.6f} works/year; first_to_last_delta={counts[2024] - counts[2021]}; "
            f"total={sum(counts.values())}. Only records first deposited in Crossref on or before {CUTOFF} are "
            "counted. The database differs from the Scopus counts used as model input, but both index some of the "
            "same publications. The counts do not establish attack frequency, severity or effectiveness."
        ),
        publication_date=CUTOFF, evidence_date=CUTOFF, available_at=CUTOFF,
        source_document_id="crossref-threat-publication-trends",
        source_locator=f"Crossref:threat-publication-trend:{threat_id}:2021-2024:created<={CUTOFF}",
        evidence_type="academic_publication_trend", allowed_claim_types=["directional_publication_trend"],
        prohibited_claim_types=["attack_frequency", "attack_severity", "causal_effectiveness"], threat_ids=[threat_id],
    )
    return record, direction([counts[year] for year in YEARS])


def _require_admissible(pack: dict[str, Any], record: dict[str, Any]) -> None:
    """The unchanged Stage 1 validator must accept a directional claim that cites this record."""
    validate_critic_assessment(
        {
            "case_id": pack["case_id"], "critic_type": "attack_feasibility", "stance": 1,
            "evidence_sufficiency": "PARTIAL", "unresolved_questions": [], "unsupported_specificity_detected": False,
            "claims": [{"claim_id": "C1", "statement": record["content"], "evidence_ids": [record["evidence_id"]],
                        "forecast_component": "THREAT_TRAJECTORY", "forecast_relation": "SUPPORTS_FORECAST"}],
            "stance_basis": {"supporting_claim_ids": ["C1"], "challenging_claim_ids": [],
                             "decision": "SUPPORT_DOMINATES", "rationale": "admissibility check"},
        },
        evidence_pack=pack, expected_critic_type=CriticType.ATTACK_FEASIBILITY,
    )


def build_input(case: TrendCase, condition: str) -> dict[str, Any]:
    data = stage0_input(case.case_id, case.threat, case.pmt)
    if case.pmt in TERMS:
        data = correct(data, case.pmt)
    pack = data["evidence_pack"]
    state = pack["forecast_summary"]["threat_state"]
    if state["state_modality"] != case.modality:
        raise ValueError(f"{case.threat}: the forecast modality is {state['state_modality']}.")
    result = {**data, "forecast_direction": state["direction"], "added": [], "record_direction": None}
    if condition == "ORIGINAL":
        return result

    if case.modality == "NoP":
        record, trend = _publication_record(case, pack["threat_id"])
    else:
        entry = next(item for item in load_json(INCIDENT_COUNTS)["records"] if item["threat"] == case.threat)
        record, trend = _incident_record(entry, pack["threat_id"]), entry["direction"]

    pack, prompt = copy.deepcopy(pack), json.loads(data["forecast_data"])
    if record["evidence_id"] in {item["evidence_id"] for item in pack["evidence"]}:
        raise ValueError(f"{case.threat}: the added record is already part of the evidence pack.")
    slot = "technical_literature" if case.modality == "NoP" else "observed_threat_reality"
    pack["evidence"].append(record)
    prompt["evidence"].append(
        {key: ([slot] if key == "retrieval_slots" else record[key]) for key in prompt["evidence"][0]}
    )
    metadata = pack["retrieval_metadata"]
    metadata["evidence_slot_coverage"][record["evidence_id"]] = [slot]
    metadata["retrieved_count"] += 1
    metadata["independent_evidence_chain_count"] += 1
    metadata["source_family_count"] = len({item["source_family"] for item in pack["evidence"]})
    for key in ("retrieved_count", "independent_evidence_chain_count", "source_family_count"):
        prompt["retrieval_summary"][key] = metadata[key]
    _require_admissible(pack, record)
    return {**result, "evidence_pack": pack, "forecast_data": json.dumps(prompt, ensure_ascii=False, indent=2),
            "added": [record], "record_direction": trend}


# Runs and report ------------------------------------------------------------------------------------------------------
def record_path(case_id: str, condition: str, seed: int) -> Path:
    return OUTPUT / "records" / f"{case_id}__{condition}__seed-{seed}.json"


def _description(case: TrendCase, condition: str, data: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case.case_id, "threat": case.threat, "modality": case.modality, "condition": condition,
        "forecast_direction": data["forecast_direction"], "record_direction": data["record_direction"],
        "added_evidence": data["added"], "forecast_data_sha256": sha256_text(data["forecast_data"]),
    }


def _job(case: TrendCase, condition: str, seed: int) -> Job:
    def generate() -> list[dict[str, Any]]:
        data = build_input(case, condition)
        return [{"experiment": OUTPUT.name, "seed": seed, **_description(case, condition, data),
                 "assessment": run_critic(data, CriticType.ATTACK_FEASIBILITY, seed=seed)}]

    return Job(f"{case.case_id} {condition} seed {seed}", (record_path(case.case_id, condition, seed),), generate)


def check() -> None:
    for case in CASES:
        for condition in CONDITIONS:
            expected = _description(case, condition, build_input(case, condition))
            for seed in SEEDS:
                stored = load_frozen(record_path(case.case_id, condition, seed))
                if stored is None or {key: stored[key] for key in expected} != expected:
                    raise ValueError(f"The input of a stored run is not reproduced: {case.case_id} {condition} seed {seed}")
        print(f"{case.threat} ({case.modality}): forecast {expected['forecast_direction']}, record {expected['record_direction']}")
    print("All inputs reproduced.")


def _threat_summary(case: TrendCase) -> dict[str, Any]:
    runs = {condition: [load_frozen(record_path(case.case_id, condition, seed)) for seed in SEEDS] for condition in CONDITIONS}
    added = runs["WITH_RECORD"]
    forecast, trend = added[0]["forecast_direction"], added[0]["record_direction"]
    opposite = {"increasing": "decreasing", "decreasing": "increasing"}
    expected = 1 if trend == forecast else -1 if trend == opposite.get(forecast) else None

    def cites_record_decisively(run: dict[str, Any]) -> bool:
        basis = run["assessment"]["stance_basis"]
        decisive = {*basis["supporting_claim_ids"], *basis["challenging_claim_ids"]}
        own = {item["evidence_id"] for item in run["added_evidence"]}
        return any(own & set(claim["evidence_ids"]) for claim in run["assessment"]["claims"] if claim["claim_id"] in decisive)

    return {
        "case_id": case.case_id, "threat": case.threat, "modality": case.modality,
        "forecast_direction": forecast, "record_direction": trend,
        "expected_stance": expected,  # None: the record is mixed, so no sign is predicted
        "stances": {condition: [run["assessment"]["stance"] for run in own] for condition, own in runs.items()},
        "decisions": {condition: [run["assessment"]["stance_basis"]["decision"] for run in own] for condition, own in runs.items()},
        "runs_with_decisive_added_record": sum(map(cites_record_decisively, added)),
        "runs_as_expected": None if expected is None else sum(run["assessment"]["stance"] == expected for run in added),
    }


def build_summary() -> dict[str, Any]:
    threats = [_threat_summary(case) for case in CASES]
    directional = lambda row, condition: mean(stance != 0 for stance in row["stances"][condition])
    return {
        "threats": threats,
        "directional_runs": {condition: {"directional": sum(s != 0 for row in threats for s in row["stances"][condition]),
                                         "total": len(threats) * len(SEEDS)} for condition in CONDITIONS},
        "sign_flip_p": sign_flip([directional(row, "WITH_RECORD") - directional(row, "ORIGINAL") for row in threats]),
        "failed_attempts": failed_attempts(OUTPUT),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Rebuild the inputs of the stored runs without inference")
    mode.add_argument("--run", action="store_true", help="Run missing critic runs (one-slot server)")
    mode.add_argument("--report", action="store_true", help="Summarize the stored runs without inference")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.run:
        jobs = [_job(case, condition, seed) for seed in SEEDS for case in CASES for condition in CONDITIONS]
        raise SystemExit(run_jobs(OUTPUT, jobs, slots=1))
    else:
        write_summary(OUTPUT / "summary.json", build_summary())


if __name__ == "__main__":
    main()
