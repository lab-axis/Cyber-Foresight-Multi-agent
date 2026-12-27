"""Do the recommendations of the framework depend on the case, or only on the run? (no inference)

The three runs (seeds 42, 43 and 44) of each of the 15 cases are compared with one another. A run is the
triple of its KR, EU and US recommendations, and the agreement of two runs is the share of jurisdictions with
the same label. The test compares the agreement of runs of the same case with that of runs of different cases
by reassigning the 45 runs to the cases at random. It is repeated with the runs reassigned only within the seven
original and within the eight extension cases, and with one case omitted at a time.

The records are those of Stage7.main_case_seed_robustness and Stage7.extension_cases (isolated lenses).

Run from Multi-Agent (about two minutes):
  py -3 -m Stage7.case_separation
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "Multi-Agent" / "Results" / "Stage7"
OUTPUT = RESULTS / "case_separation" / "summary.json"
SEEDS = (42, 43, 44)
FOLDERS = {"main_case_seed_robustness": 7, "extension_cases": 8}  # number of original and extension cases
CONDITION = "ISOLATED_LENSES"
RNG_SEED = 20260916

Run = tuple[str, ...]  # recommendations of one run in the order of the jurisdictions


def load_runs(root: Path = RESULTS) -> dict[tuple[str, int], Run]:
    """Return the recommendations by case and seed, and check that no run or jurisdiction is missing."""
    runs: dict[tuple[str, int], Run] = {}
    for folder, expected in FOLDERS.items():
        cases = set()
        for path in sorted((root / folder / "records").glob("*.json")):
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["variant"] != CONDITION or saved["seed"] not in SEEDS:
                continue
            labels = {row["scenario_id"]: row["recommendation"] for row in saved["records"]}
            key = (saved["case_id"], saved["seed"])
            if len(labels) != 3 or key in runs:
                raise ValueError(f"Incomplete or duplicate run: {path}")
            runs[key] = tuple(labels[scenario] for scenario in sorted(labels))
            cases.add(saved["case_id"])
        if len(cases) != expected or any((case, seed) not in runs for case in cases for seed in SEEDS):
            raise ValueError(f"{folder} does not hold {expected} cases with seeds {SEEDS}")
    return runs


def separation_test(runs: dict[tuple[str, int], Run], sets: list[list[str]], permutations: int) -> dict[str, Any]:
    """Compare agreement within and between cases, with runs reassigned to the cases inside each set.

    The p value counts the observed assignment as one draw.
    """
    tables = []
    for cases in sets:
        rows = [runs[case, seed] for case in cases for seed in SEEDS]
        tables.append([[sum(x == y for x, y in zip(a, b)) for b in rows] for a in rows])

    def matches(orders: list[list[int]]) -> int:
        return sum(
            same[a][b] + same[a][c] + same[b][c]
            for same, order in zip(tables, orders)
            for a, b, c in zip(order[::3], order[1::3], order[2::3])
        )

    orders = [list(range(len(same))) for same in tables]
    observed = matches(orders)
    total = sum(same[a][b] for same in tables for a, b in itertools.combinations(range(len(same)), 2))
    pairs_within = sum(len(same) for same in tables)  # three runs per case give three pairs
    pairs_all = sum(len(same) * (len(same) - 1) // 2 for same in tables)
    width = len(next(iter(runs.values())))
    generator = random.Random(RNG_SEED)
    reached = 0
    for _ in range(permutations):
        for order in orders:
            generator.shuffle(order)
        reached += matches(orders) >= observed
    return {
        "agreement_same_case": observed / (pairs_within * width),
        "agreement_different_cases": (total - observed) / ((pairs_all - pairs_within) * width),
        "permutations": permutations,
        "p": (reached + 1) / (permutations + 1),
    }


def build_summary(permutations: int = 1_000_000, permutations_omitted: int = 200_000) -> dict[str, Any]:
    runs = load_runs()
    cases = sorted({case for case, _ in runs})
    original = [case for case in cases if case.startswith("main__")]
    extension = [case for case in cases if not case.startswith("main__")]
    summary: dict[str, Any] = {"version": "case-separation-v1", "seeds": SEEDS, "cases": len(cases)}
    for name, sets in {"all_cases": [cases], "within_each_set": [original, extension]}.items():
        omitted = {
            case: separation_test(runs, [[c for c in chosen if c != case] for chosen in sets], permutations_omitted)["p"]
            for case in cases
        }
        summary[name] = {
            **separation_test(runs, sets, permutations),
            "p_one_case_omitted": omitted,
            "p_one_case_omitted_maximum": max(omitted.values()),
        }
    return summary


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(build_summary(), indent=2, ensure_ascii=False) + "\n"
    OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {OUTPUT}")
