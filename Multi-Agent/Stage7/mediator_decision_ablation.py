"""Effect of removing the Mediator output on the Stage 4 recommendations.

Stage7.mediator_ablation stores the final assessments that both critics give without the Mediator at seed 42. This
module carries them forward to Stage 4. Only what the Mediator produces is removed: the adjudications, the required
revisions, the matched claims and the evidence gaps, together with the second round that only the Mediator can request.
Evidence, scenarios, prompts and all other fields stay as they are. The reference is Stage7.main_case_seed_robustness.

Run from Multi-Agent:
  py -3 -m Stage7.mediator_decision_ablation --check
  py -3 -m Stage7.mediator_decision_ablation --run     # two-slot server
  py -3 -m Stage7.mediator_decision_ablation --report
"""

from __future__ import annotations

import argparse
import copy
import functools
import random
from typing import Any

from pydantic import Field

from Stage1.schema import ForecastRelation
from Stage2.schema import MediatorAdjudication
from Stage3.builder import _forecast_evidence_ids, _sorted_unique
from Stage3.context_schema import ContextualDecisionObject
from Stage3.schema import Stage2CritiqueSummary
from Stage7 import mediator_ablation as critics
from Stage7.case_cluster_statistics import write_summary
from Stage7.condition_runs import P1, Arm, Design, freeze, lens_jobs, load_frozen, replay, run_jobs
from Stage7.condition_statistics import MAIN_CASES, Run, compare, condition_runs, permutation_test
from Stage7.loaders import sha256_json
from Stage7.main_case_seed_robustness import reference_runs


VARIANT = "MEDIATOR_REMOVED"
TWO_ROUND_CASE = critics.TWO_ROUND_CASE
RECOMMEND, PILOT, HOLD = (1, 1, 1), (1, 1, 0), (1, 0, 0)  # lens stances that give this recommendation
RECORDED = {  # recommendations in the five reference runs, for each run the most frequent one of the three scenarios
    "main__ddos__nlp_llm": (HOLD, HOLD, HOLD, HOLD, HOLD),
    "main__malware__anomaly_detection": (RECOMMEND, RECOMMEND, RECOMMEND, RECOMMEND, PILOT),
    "main__ransomware__cryptography": (PILOT, PILOT, PILOT, HOLD, HOLD),
    "main__insider_threat__cryptography": (HOLD, HOLD, HOLD, PILOT, PILOT),
    "main__brute_force__ids_ips": (HOLD, RECOMMEND, PILOT, PILOT, PILOT),
    "main__targeted_attack__access_control": (PILOT, HOLD, HOLD, HOLD, HOLD),
    "main__session_hijacking__https": (PILOT, PILOT, PILOT, HOLD, HOLD),
}
DESIGN = Design("mediator_decision_ablation", ((VARIANT, P1),), (42, 43, 44, 45, 46), MAIN_CASES)


class CritiqueSummaryWithoutMediator(Stage2CritiqueSummary):
    final_mediator_adjudications: list[MediatorAdjudication] = Field(default_factory=list, max_length=0)


class DecisionObjectWithoutMediator(ContextualDecisionObject):
    stage2_critique_summary: CritiqueSummaryWithoutMediator


def _post_assessments(source: dict[str, Any]) -> dict[str, dict[str, Any]]:
    posts = {}
    for role in critics.ROLES:
        path = critics._record_path(source, role, False)
        record = critics._load_checked(path)
        if record is None or record["identity"] != critics._identity(source, role, False):
            raise ValueError(f"The assessment without the Mediator is missing or belongs to another input: {path}")
        posts[role.value] = critics._validate_post(source, role, record["assessment"]).model_dump(mode="json")
    return posts


def remove_mediator(objects: list[dict[str, Any]], posts: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace the content of the Mediator in the stored contextual objects of one case."""
    attack, defense = posts["attack_feasibility"], posts["defense_robustness"]
    questions = lambda post: _sorted_unique([str(item) for item in post.get("unresolved_questions", [])])
    evidence = lambda relation: _sorted_unique(
        _forecast_evidence_ids(attack, relation) + _forecast_evidence_ids(defense, relation)
    )
    base_id = objects[0]["base_decision_object_id"]
    new_base_id = f"{base_id.rsplit('__', 1)[0]}__{sha256_json({'base': base_id, 'posts': posts})[:16]}"
    result = []
    for original in objects:
        obj = copy.deepcopy(original)
        if obj["base_decision_object_id"] != base_id:
            raise ValueError("The scenarios of one case refer to different base objects.")
        obj["stage2_critique_summary"] = {
            "attack_post_stance": attack["stance"],
            "defense_post_stance": defense["stance"],
            "final_mediator_adjudications": [],
            "matched_resolved_claim_ids": [],
            "matched_unresolved_claim_ids": [],
            "required_revisions": [],
            "attack_post_unresolved_questions": questions(attack),
            "defense_post_unresolved_questions": questions(defense),
        }
        obj["unresolved_evidence_gaps"] = []
        obj["supporting_evidence_ids"] = evidence(ForecastRelation.SUPPORTS_FORECAST)
        obj["contradictory_evidence_ids"] = evidence(ForecastRelation.CHALLENGES_FORECAST)
        obj["base_decision_object_id"] = new_base_id
        prefix, old_hash = original["decision_object_id"].replace(base_id, new_base_id).rsplit("__", 1)
        obj["decision_object_id"] = f"{prefix}__{sha256_json({'object': old_hash, 'base': new_base_id})[:16]}"
        result.append(DecisionObjectWithoutMediator.model_validate(obj).model_dump(mode="json"))
    return result


@functools.cache
def arms() -> dict[str, Arm]:
    """Rebuild the decision objects of the seven cases and compare them with the stored ones."""
    result = {}
    for source in critics._sources():
        bundle = source["bundle"]
        posts = _post_assessments(source)
        payload = {
            "case_id": bundle.case_id,
            "source_stage3_context_artifact_sha256": bundle.stage3_context["artifact_sha256"],
            "rounds_with_mediator": len(source["result"]["rounds"]),
            "post_assessments_without_mediator": posts,
            "contextual_decision_objects": remove_mediator(bundle.contextual_objects, posts),
        }
        path = DESIGN.folder / "decision_objects" / f"{bundle.case_id}.json"
        stored = load_frozen(path) or freeze(path, payload)
        if {k: v for k, v in stored.items() if k != "sha256"} != payload:
            raise ValueError(f"The stored object without the Mediator differs from the rebuilt one: {path}")
        result[bundle.case_id] = Arm(
            case_id=bundle.case_id,
            # The variant runner calls ContextualDecisionObject.model_validate, which keeps instances of a subclass.
            contextual_objects=[DecisionObjectWithoutMediator.model_validate(item) for item in payload["contextual_decision_objects"]],
            stage3_context={"artifact_sha256": stored["sha256"]},
            stage6={"artifact_sha256": bundle.stage6["artifact_sha256"]},
        )
    return result


def _arm(case_id: str, variant: str, seed: int) -> Arm:
    return arms()[case_id]


def detection_rates(repetitions: int = 200) -> dict[str, float]:
    """How often the permutation test of the recommendations is significant for simulated effects.

    A simulated run draws one of the five recorded recommendations of each case and gives it to all three scenarios.
    """
    generator, lower = random.Random(7), {RECOMMEND: PILOT, PILOT: HOLD, HOLD: HOLD}
    malware, ddos = "main__malware__anomaly_detection", "main__ddos__nlp_llm"

    def step_down(share: float):
        return lambda case, value: lower[value] if generator.random() < share else value

    effects = {
        "no_change": lambda case, value: value,
        "malware_all_hold": lambda case, value: HOLD if case == malware else value,
        "ddos_all_pilot": lambda case, value: PILOT if case == ddos else value,
        "malware_all_hold_and_ddos_all_pilot": lambda case, value: {malware: HOLD, ddos: PILOT}.get(case, value),
        "each_output_one_step_down_with_probability_0.3": step_down(0.3),
        "each_output_one_step_down_with_probability_0.6": step_down(0.6),
    }

    def runs(effect) -> list[Run]:
        return [{case: dict.fromkeys(("KR", "EU", "US"), effect(case, generator.choice(values)))
                 for case, values in RECORDED.items()} for _ in range(5)]

    unchanged = effects["no_change"]
    return {name: sum(permutation_test(runs(unchanged), runs(effect), list(RECORDED), "recommendation")["exact_p"] < 0.05
                      for _ in range(repetitions)) / repetitions for name, effect in effects.items()}


def build_summary() -> dict[str, Any]:
    with_mediator, without = reference_runs(), condition_runs(DESIGN, VARIANT)
    return {
        "all_cases": compare(with_mediator, without, MAIN_CASES),
        "one_round_cases": compare(with_mediator, without, [case for case in MAIN_CASES if case != TWO_ROUND_CASE]),
        "simulated_detection_rates": detection_rates(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Rebuild the inputs and the stored results without inference")
    mode.add_argument("--run", action="store_true", help="Run missing Stage 4 runs (two-slot server)")
    mode.add_argument("--report", action="store_true", help="Summarize the stored runs without inference")
    args = parser.parse_args()
    if args.check:
        print(f"{replay(lens_jobs(DESIGN, _arm))} stored recommendations reproduced.")
    elif args.run:
        raise SystemExit(run_jobs(DESIGN.folder, lens_jobs(DESIGN, _arm), slots=2))
    else:
        write_summary(DESIGN.folder / "summary.json", build_summary())


if __name__ == "__main__":
    main()
