"""Variation of the Stage 4 recommendations of the seven main cases over five seeds.

The runs repeat the three isolated lenses on the frozen Stage 3 decision objects. They are also the reference
condition of Stage7.mediator_decision_ablation and Stage7.prompt_remaining_cases. The first three seeds are compared
with the stored runs of the same seeds, which were made on another machine.

Run from Multi-Agent:
  py -3 -m Stage7.main_case_seed_robustness --check
  py -3 -m Stage7.main_case_seed_robustness --run     # two-slot server
  py -3 -m Stage7.main_case_seed_robustness --report
"""

from __future__ import annotations

import argparse
import functools
from typing import Any

from Stage7.case_cluster_statistics import write_summary
from Stage7.condition_runs import P1, RESULTS, ROOT, Design, lens_jobs, replay, run_jobs
from Stage7.condition_statistics import MAIN_CASES, compare, condition_runs, main_runs, profile
from Stage7.loaders import CaseBundle, load_json, load_main_case_bundles


VARIANT = "ISOLATED_LENSES"
DESIGN = Design("main_case_seed_robustness", ((VARIANT, P1),), (42, 43, 44, 45, 46), MAIN_CASES)
PROMPT_KEYS = ("case_id", "lens_type", "payload_sha256", "system_prompt_sha256", "user_prompt_sha256", "response_schema_sha256")


@functools.cache
def _bundles() -> dict[str, CaseBundle]:
    return {bundle.case_id: bundle for bundle in load_main_case_bundles(ROOT)}


def main_arm(case_id: str, variant: str, seed: int) -> CaseBundle:
    return _bundles()[case_id]


def reference_runs() -> dict[int, Any]:
    return condition_runs(DESIGN, VARIANT)


def _prompts(folder) -> set[tuple[str, ...]]:
    identities = (load_json(path)["identity"] for path in folder.glob("*.json"))
    return {tuple(identity[key] for key in PROMPT_KEYS) for identity in identities}


def check() -> None:
    own = _prompts(DESIGN.folder / "variant_checkpoints" / DESIGN.axis / VARIANT)
    if own != _prompts(RESULTS / "variant_checkpoints" / "B_SEED_ROBUSTNESS" / "ISOLATED_LENSES"):
        raise ValueError("The prompts differ from those of the stored runs at seeds 43 and 44.")
    print(f"{len(own)} prompts identical to those of the stored runs; "
          f"{replay(lens_jobs(DESIGN, main_arm))} stored recommendations reproduced.")


def build_summary() -> dict[str, Any]:
    runs = reference_runs()
    return {"seed_variation": profile(runs, MAIN_CASES), "stored_runs_vs_repetition": compare(main_runs(), runs, MAIN_CASES)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Rebuild the inputs and the stored results without inference")
    mode.add_argument("--run", action="store_true", help="Run missing Stage 4 runs (two-slot server)")
    mode.add_argument("--report", action="store_true", help="Summarize the stored runs without inference")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.run:
        raise SystemExit(run_jobs(DESIGN.folder, lens_jobs(DESIGN, main_arm), slots=2))
    else:
        write_summary(DESIGN.folder / "summary.json", build_summary())


if __name__ == "__main__":
    main()
