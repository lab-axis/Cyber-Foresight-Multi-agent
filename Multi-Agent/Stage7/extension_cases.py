"""Eight further threat-mitigation relations through Stage 1 to 4, with isolated lenses and with one joint agent.

The relations meet the evidence criteria of the main regime representatives and have decision-side guidance. They were
taken from a random order of all such relations: the first one in each forecast regime, then the next ones, always with
a threat that no main or selected case has. The published findings on each mitigation are in literature.csv.
Technologies with a corrected publication count use the corrected record.

Run from Multi-Agent:
  py -3 -m Stage7.extension_cases --check
  py -3 -m Stage7.extension_cases --run-critiques  # Stage 1 and 2, one-slot server
  py -3 -m Stage7.extension_cases --run-lenses     # Stage 4, two-slot server
  py -3 -m Stage7.extension_cases --report
"""

from __future__ import annotations

import argparse
import csv
import functools
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from unittest import mock

import Stage0.decision_evidence as decision_evidence
import Stage3.context_builder as context_builder
from Stage0.schema import EvidenceRecord
from Stage3.builder import build_stage3_bundle
from Stage7.case_cluster_statistics import write_summary
from Stage7.condition_runs import (
    CUTOFF, EVALUATION_MODE, P1, RESULTS, ROOT, SNAPSHOT_ID, Arm, Design, Job, failed_attempts, freeze, joint_jobs,
    lens_jobs, load_frozen, replay, run_critique, run_jobs, stage0_input, stored_arm,
)
from Stage7.condition_statistics import MAIN_CASES, compare, condition_runs, main_runs, profile
from Stage7.loaders import sha256_json, sha256_text
from Stage7.publication_trend_correction import TERMS, correct


OUTPUT = RESULTS / "extension_cases"
LITERATURE = OUTPUT / "literature.csv"
CRITIQUE_SEED = 42
REGISTRY_VERSION = "round2-extension-action-evidence-v1"  # source identifier that enters the decision-object IDs


@dataclass(frozen=True)
class ExtensionCase:
    case_id: str
    threat: str
    pmt: str
    regime: str  # gap and slope of the forecast, as in Stage1.cases


CASES = (
    ExtensionCase("ext__trojan__cryptography", "Trojan", "CRYPTOGRAPHY", "large+steep"),
    ExtensionCase("ext__advanced_persistent_threat__access_control", "Advanced persistent threat", "ACCESS CONTROL", "large+mod"),
    ExtensionCase("ext__account_hijacking__access_control", "Account Hijacking", "ACCESS CONTROL", "mod+steep"),
    ExtensionCase("ext__backdoor__anomaly_detection", "Backdoor", "ANOMALY DETECTION", "mod+low"),
    ExtensionCase("ext__phishing__nlp_llm", "Phishing", "NLP/LLM", "small+low"),
    ExtensionCase("ext__dns_spoofing__cryptography", "DNS Spoofing", "CRYPTOGRAPHY", "unassigned"),
    ExtensionCase("ext__iot_device_attack__cryptography", "IoT Device Attack", "CRYPTOGRAPHY", "large+mod"),
    ExtensionCase("ext__supply_chain__cryptography", "Supply Chain", "CRYPTOGRAPHY", "large+mod"),
)
CASE_IDS = tuple(case.case_id for case in CASES)
ISOLATED = Design("extension_cases", (("ISOLATED_LENSES", P1),), (42, 43, 44), CASE_IDS)
JOINT = Design("extension_cases", (("JOINT_SINGLE_AGENT", P1),), (42, 43, 44), CASE_IDS)


# Inputs ---------------------------------------------------------------------------------------------------------------
@functools.cache
def read_literature() -> dict[str, dict[str, dict[str, str]]]:
    """Case -> SUPPORT or CHALLENGE -> published finding."""
    with LITERATURE.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        if not all(row.values()) or date.fromisoformat(row["publication_date"]) > date.fromisoformat(CUTOFF):
            raise ValueError(f"{row['record_id']}: an empty field, or published after {CUTOFF}.")
        result.setdefault(row["case_id"], {})[row["direction"]] = row
    if len(rows) != 2 * len(CASES) or any(set(result.get(case, {})) != {"SUPPORT", "CHALLENGE"} for case in CASE_IDS):
        raise ValueError("Each case needs one SUPPORT and one CHALLENGE finding.")
    return result


def _records(threat_id: str, pmt_id: str, findings: dict[str, dict[str, str]]) -> list[EvidenceRecord]:
    """Same record form as Stage0/action_evidence.py for the main cases."""
    records = []
    for direction, claim_type in (("SUPPORT", "action_effectiveness"), ("CHALLENGE", "action_limitation")):
        row = findings[direction]
        content = " ".join(row["summary"].split())
        digest = sha256_text(content)
        record = EvidenceRecord(
            evidence_id=f"{row['record_id']}_{digest[:16].upper()}", source_registry_id=row["record_id"],
            source_family="K", source=row["source_name"], publication_date=row["publication_date"],
            evidence_date=None, available_at=row["publication_date"], source_document_id=row["source_document_id"],
            source_locator=f"{row['source_uri']}#curated-finding-{direction.lower()}",
            source_snapshot_id=REGISTRY_VERSION, evidence_chain_id=f"action-evidence:{row['source_document_id']}",
            evidence_type="curated_action_finding", retrieval_role="decision_action_curated",
            allowed_claim_types=(claim_type,),
            prohibited_claim_types=("product_roi", "product_tco", "exact_budget", "exact_staffing_count",
                                    "universal_control_effectiveness"),
            threat_ids=(threat_id,), pmt_ids=(pmt_id,), content=content, content_hash=digest,
        )
        record.validate()
        records.append(record)
    return sorted(records, key=lambda item: item.evidence_id)


@contextmanager
def _literature_of(records: list[EvidenceRecord], findings: dict[str, dict[str, str]]) -> Iterator[None]:
    """Offer only the literature of this case to Stage 3, with the publisher that literature.csv names."""
    manifest = {"registry_version": REGISTRY_VERSION, "snapshot_id": REGISTRY_VERSION, "cutoff": CUTOFF,
                "registry_sha256": sha256_json([record.to_dict() for record in records]), "pair_count": 1}
    groups = {row["record_id"].upper(): row["publisher_group"].upper() for row in findings.values()}
    original = decision_evidence._publisher_group
    with (mock.patch.object(context_builder, "load_action_evidence_records", lambda: (records, manifest)),
          mock.patch.object(decision_evidence, "_publisher_group",
                            lambda record: groups.get(record.source_registry_id.upper()) or original(record))):
        yield


def build_input(case: ExtensionCase) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stage 0 configuration and input."""
    config = {"snapshot_id": SNAPSHOT_ID, "threat": case.threat, "pmt": case.pmt, "analysis_cutoff_date": CUTOFF,
              "evaluation_mode": EVALUATION_MODE, "case_id": case.case_id, "min_covered_evidence_slots": 5,
              "min_source_families": 4}
    data = stage0_input(case.case_id, case.threat, case.pmt)
    if case.pmt in TERMS:
        data = correct(data, case.pmt)
    metadata = data["evidence_pack"]["retrieval_metadata"]
    if len(metadata["covered_evidence_slots"]) < 5 or metadata["source_family_count"] < 4:
        raise ValueError(f"{case.case_id}: fewer than five evidence slots or four source families.")
    return config, data


def _decision_objects(case: ExtensionCase, stage2_result: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic Stage 3 with the literature of this case; no model call."""
    config, data = build_input(case)
    pack, findings = data["evidence_pack"], read_literature()[case.case_id]
    base = build_stage3_bundle(evidence_pack=pack, stage0_config=config, stage2_result=stage2_result).model_dump(mode="json")
    with _literature_of(_records(pack["threat_id"], pack["pmt_id"], findings), findings):
        bundle = context_builder.build_contextual_stage3_bundle(
            project_root=ROOT, evidence_pack=pack, base_stage3_bundle=base, base_stage3_input_fingerprint=sha256_json(base))
    return [item.model_dump(mode="json") for item in bundle.contextual_decision_objects]


# Runs -----------------------------------------------------------------------------------------------------------------
def upstream_path(case_id: str) -> Path:
    return OUTPUT / "upstream_records" / f"{case_id}__seed-{CRITIQUE_SEED}.json"


def _upstream_job(case: ExtensionCase) -> Job:
    def generate() -> list[dict[str, Any]]:
        config, data = build_input(case)
        result = run_critique(data, config, seed=CRITIQUE_SEED, workspace=OUTPUT / "upstream" / f"seed-{CRITIQUE_SEED}")
        return [{
            "experiment": OUTPUT.name, "case_id": case.case_id, "regime": case.regime, "seed": CRITIQUE_SEED,
            "forecast_data_sha256": sha256_text(data["forecast_data"]), "stage0_config": config, "stage2_result": result,
        }]

    return Job(f"upstream {case.case_id} seed {CRITIQUE_SEED}", (upstream_path(case.case_id),), generate)


@functools.cache
def _arm(case_id: str) -> Arm:
    """Rebuild the decision objects of a case and compare them with the stored ones."""
    upstream = load_frozen(upstream_path(case_id))
    if upstream is None:
        raise SystemExit(f"Run --run-critiques first: {case_id}")
    payload = {
        "case_id": case_id, "upstream_sha256": upstream["sha256"],
        "literature_sha256": sha256_json(read_literature()[case_id]),
        "contextual_decision_objects": _decision_objects(CASES[CASE_IDS.index(case_id)], upstream["stage2_result"]),
    }
    path = OUTPUT / "decision_objects" / f"{case_id}.json"
    stored = load_frozen(path) or freeze(path, payload)
    if {k: v for k, v in stored.items() if k != "sha256"} != payload:
        raise ValueError(f"The literature or the upstream result changed after Stage 4: {path}")
    return stored_arm(case_id, stored)


def _stage4_jobs() -> list[Job]:
    def arm_of(case_id: str, variant: str, seed: int) -> Arm:
        return _arm(case_id)

    return [*lens_jobs(ISOLATED, arm_of), *joint_jobs(JOINT, arm_of)]


def check() -> None:
    for case in CASES:
        if load_frozen(upstream_path(case.case_id))["forecast_data_sha256"] != sha256_text(build_input(case)[1]["forecast_data"]):
            raise ValueError(f"The input of the stored run is not reproduced: {case.case_id}")
    print(f"{len(CASES)} inputs and {replay(_stage4_jobs())} stored recommendations reproduced.")


# Report ---------------------------------------------------------------------------------------------------------------
def _critics(case: ExtensionCase) -> dict[str, Any]:
    result = load_frozen(upstream_path(case.case_id))["stage2_result"]
    stances = lambda role: [result[f"{role}_{phase}_assessment"]["stance"] for phase in ("pre", "post")]
    return {"regime": case.regime, "attack_before_after": stances("attack"), "defense_before_after": stances("defense"),
            "rounds": len(result["rounds"]),
            "adjudications": dict(Counter(item["outcome"] for item in result["final_adjudications"]))}


def build_summary() -> dict[str, Any]:
    isolated, joint = condition_runs(ISOLATED, "ISOLATED_LENSES"), condition_runs(JOINT, "JOINT_SINGLE_AGENT")
    return {
        "critics": {case.case_id: _critics(case) for case in CASES},
        "isolated_lenses": profile(isolated, CASE_IDS),
        "main_cases_for_reference": profile(main_runs(), MAIN_CASES),  # the two sets are not pooled
        "isolated_vs_joint": compare(isolated, joint, CASE_IDS),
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
        raise SystemExit(run_jobs(OUTPUT, [_upstream_job(case) for case in CASES], slots=1))
    elif args.run_lenses:
        raise SystemExit(run_jobs(OUTPUT, _stage4_jobs(), slots=2))
    else:
        write_summary(OUTPUT / "summary.json", build_summary())


if __name__ == "__main__":
    main()
