"""Prompt paraphrases on the four main cases outside the representative subset.

Stage7.prompt_seed_robustness compares the canonical prompt with two paraphrases on three representative cases at
seeds 42, 43 and 44. This module adds the same runs for the other four cases and compares the prompts over all seven.

Run from Multi-Agent:
  py -3 -m Stage7.prompt_remaining_cases --check
  py -3 -m Stage7.prompt_remaining_cases --run     # two-slot server
  py -3 -m Stage7.prompt_remaining_cases --report
"""

from __future__ import annotations

import argparse
from typing import Any

from Stage7 import prompt_seed_robustness as representative
from Stage7.case_cluster_statistics import write_summary
from Stage7.condition_runs import P2, P3, ROOT, Design, lens_jobs, replay, run_jobs
from Stage7.condition_statistics import MAIN_CASES, Run, _by_case, compare, condition_runs, holm, main_runs
from Stage7.config import SENSITIVITY_CASE_IDS
from Stage7.main_case_seed_robustness import main_arm, reference_runs
from Stage7.variants import LENSES


SEEDS = (42, 43, 44)
CASES = tuple(case for case in MAIN_CASES if case not in SENSITIVITY_CASE_IDS)
DESIGN = Design("prompt_remaining_cases", ((P2, P2), (P3, P3)), SEEDS, CASES)


def _representative_runs(prompt: str) -> dict[int, Run]:
    return {seed: _by_case(
        (key, tuple(record.stance_by_lens[lens] for lens in LENSES))
        for key, record in representative._records(representative._result_path(ROOT, prompt, seed)).items()
    ) for seed in SEEDS}


def _seven_cases(own: dict[int, Run], stored: dict[int, Run]) -> dict[int, Run]:
    """The remaining cases from the own runs and the representative cases from the stored ones."""
    return {seed: {**{case: own[seed][case] for case in CASES}, **{case: stored[seed][case] for case in SENSITIVITY_CASE_IDS}}
            for seed in SEEDS}


def build_summary() -> dict[str, Any]:
    canonical = _seven_cases(reference_runs(), main_runs())
    summary = {prompt: compare(canonical, _seven_cases(condition_runs(DESIGN, prompt), _representative_runs(prompt)), MAIN_CASES)
               for prompt in (P2, P3)}
    for prompt, p in holm({prompt: data["recommendation"]["exact_p"] for prompt, data in summary.items()}).items():
        summary[prompt]["recommendation"]["exact_p_holm"] = p
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Rebuild the inputs and the stored results without inference")
    mode.add_argument("--run", action="store_true", help="Run missing Stage 4 runs (two-slot server)")
    mode.add_argument("--report", action="store_true", help="Summarize the stored runs without inference")
    args = parser.parse_args()
    if args.check:
        print(f"{replay(lens_jobs(DESIGN, main_arm))} stored recommendations reproduced.")
    elif args.run:
        raise SystemExit(run_jobs(DESIGN.folder, lens_jobs(DESIGN, main_arm), slots=2))
    else:
        write_summary(DESIGN.folder / "summary.json", build_summary())


if __name__ == "__main__":
    main()
