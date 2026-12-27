"""Runner shared by the Stage 7 experiments that repeat Stage 1, 2 or 4 under one changed condition.

Every run is stored once with a hash of its content and is never replaced, so an interrupted experiment
continues where it stopped. A failed attempt is logged and repeated with the same input and seed.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import platform
import sys
import time
from collections.abc import Callable, Coroutine, Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest import mock

import requests

from Stage0.agent_input import build_agent_input
from Stage1.artifact import freeze_stage1_critic_checkpoint
from Stage1.schema import CriticType
from Stage7 import variant_generation as generation
from Stage7.loaders import load_json, sha256_json


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "Multi-Agent" / "Results" / "Stage7"
SNAPSHOT_ID = "stage0-2026-09-13-v4"
CUTOFF = "2024-12-31"
EVALUATION_MODE = "ex_ante_replay"
RUNNER_VERSION = "stage7-condition-runner-v1"
TOTAL_CONTEXT = 131072
MAX_ATTEMPTS = 3
P1, P2, P3 = "P1_CANONICAL", "P2_EVIDENCE_FIRST", "P3_DECISION_FIRST"


# Stored runs ----------------------------------------------------------------------------------------------------------
def load_frozen(path: Path) -> dict[str, Any] | None:
    """Read a stored result and check its hash."""
    if not path.exists():
        return None
    value = load_json(path)
    if value.get("sha256") != sha256_json({k: v for k, v in value.items() if k != "sha256"}):
        raise ValueError(f"Result hash mismatch: {path}")
    return value


def freeze(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Store a result once."""
    if path.exists():
        raise FileExistsError(f"A stored result is never replaced: {path}")
    result = {**payload, "sha256": sha256_json(payload)}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    partial.replace(path)
    return result


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def server_state(slots: int) -> dict[str, Any]:
    """Check the number of slots of the running llama.cpp server and describe the environment for the record."""
    base = os.getenv("LLAMA_SERVER_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
    try:
        build = requests.get(f"{base}/props", timeout=10).json().get("build_info")
        found = len(requests.get(f"{base}/slots", timeout=10).json())
    except (requests.RequestException, ValueError) as exc:
        raise SystemExit(f"No llama.cpp server at {base}.\n{exc}") from exc
    if found != slots:
        raise SystemExit(f"These runs need {slots} slot(s) with {TOTAL_CONTEXT} tokens in total; the server has {found}.")
    return {"build": build, "slots": slots, "python": platform.python_version()}


@dataclass(frozen=True)
class Job:
    label: str
    paths: tuple[Path, ...]  # results of this job; the joint agent answers several cases in one job
    generate: Callable[[], list[dict[str, Any]]]


def run_jobs(folder: Path, jobs: list[Job], *, slots: int) -> int:
    """Run the missing jobs one after another. Return the number of jobs that are still missing."""
    pending = [job for job in jobs if any(load_frozen(path) is None for path in job.paths)]
    print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} finished, {len(pending)} pending", flush=True)
    if not pending:
        return 0
    environment, missing = server_state(slots), []
    for index, job in enumerate(pending, 1):
        print(f"\n[{index}/{len(pending)}] {job.label}", flush=True)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            started = time.monotonic()
            try:
                payloads = job.generate()
            except Exception as exc:  # logged, then repeated from the stored checkpoints
                entry = {"at": _now(), "job": job.label, "attempt": attempt, "error": f"{type(exc).__name__}: {str(exc)[:3000]}"}
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "failed_attempts.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
                print(f"  attempt {attempt}/{MAX_ATTEMPTS} failed: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                continue
            seconds = round(time.monotonic() - started, 1)
            for path, payload in zip(job.paths, payloads, strict=True):
                if load_frozen(path) is None:
                    freeze(path, {**payload, "attempts": attempt, "seconds_last_attempt": seconds,
                                  "finished_at": _now(), "environment": environment})
            print(f"  finished in {seconds / 60:.1f} min", flush=True)
            break
        else:
            missing.append(job.label)
    if missing:
        print("\nMissing (see failed_attempts.jsonl):\n  " + "\n  ".join(missing))
    return len(missing)


def failed_attempts(folder: Path) -> int:
    path = folder / "failed_attempts.jsonl"
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


# Stage 0 to 2 ---------------------------------------------------------------------------------------------------------
def stage0_input(case_id: str, threat: str, pmt: str) -> dict[str, Any]:
    if sys.version_info < (3, 12):
        # float sum() changed in 3.12; the stored input hashes are reproduced only from that version on.
        raise SystemExit("Python 3.12 or newer is needed to rebuild the stored inputs exactly.")
    return build_agent_input(
        project_root=ROOT, snapshot_id=SNAPSHOT_ID, threat=threat, pmt=pmt, analysis_cutoff_date=CUTOFF,
        evaluation_mode=EVALUATION_MODE, case_id=case_id,
    )


@contextlib.contextmanager
def _one_slot_runtime(seed: int) -> Iterator[None]:
    """Give Stage 1 and Stage 2 this seed and the one-slot profile of the main cases, in this process only.

    Every runtime setting is read through Stage1.runtime.get_runtime_config, so the replacement also reaches the
    server check and the identity that Stage 1 and Stage 2 store with their outputs.
    """
    import Stage1.nodes
    import Stage1.runtime as runtime
    import Stage2.nodes

    original = runtime.get_runtime_config

    def config():
        return replace(original(), seed=seed, expected_parallel_slots=1, expected_context_size=TOTAL_CONTEXT)

    def client():
        runtime.assert_llama_server_ready()
        return runtime.LlamaCppChatClient(request_concurrency=1)

    with (mock.patch.object(runtime, "get_runtime_config", config), mock.patch.object(Stage1.nodes, "get_llm", client),
          mock.patch.object(Stage2.nodes, "get_llm", client)):
        yield


def run_critic(data: dict[str, Any], critic: CriticType, *, seed: int) -> dict[str, Any]:
    """Return the Stage 1 assessment of one critic."""
    from Stage1.nodes import _run_stage1_critic
    from Stage1.prompts import ATTACK_FEASIBILITY_SYSTEM_PROMPT, DEFENSE_ROBUSTNESS_SYSTEM_PROMPT

    prompt = ATTACK_FEASIBILITY_SYSTEM_PROMPT if critic == CriticType.ATTACK_FEASIBILITY else DEFENSE_ROBUSTNESS_SYSTEM_PROMPT
    with _one_slot_runtime(seed):
        return asyncio.run(_run_stage1_critic(
            {"evidence_pack": data["evidence_pack"], "forecast_data": data["forecast_data"]},
            critic_type=critic, prompt_template=prompt,
        ))


def run_critique(data: dict[str, Any], config: dict[str, Any], *, seed: int, workspace: Path,
                 defense: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the Stage 2 result. Stage 1 and 2 store their artifacts in the workspace.

    A Defense assessment that already exists for this input and seed is reused.
    """
    from Stage1 import nodes as stage1
    from Stage2 import nodes as stage2

    async def nodes(state: dict[str, Any]) -> dict[str, Any]:
        state.update(stage1.prepare_stage1_node(state))
        state.update(await stage1.attack_feasibility_critic_node(state))
        state.update(await stage1.defense_robustness_critic_node(state))
        state.update(stage1.stage1_complete_node(state))
        state.update(stage2.prepare_stage2_node(state))
        state.update(await stage2.stage2_debate_node(state))
        state.update(stage2.stage2_complete_node(state))
        return state["stage2_debate_result"]

    with (_one_slot_runtime(seed), mock.patch.object(stage1, "_project_root", lambda: workspace),
          mock.patch.object(stage2, "_project_root", lambda: workspace)):
        if defense is not None:
            freeze_stage1_critic_checkpoint(
                project_root=workspace, evidence_pack=data["evidence_pack"], forecast_data=data["forecast_data"],
                critic_type=CriticType.DEFENSE_ROBUSTNESS, assessment=defense,
            )
        return asyncio.run(nodes({**data, "stage0_config": config}))


# Stage 4 --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Arm:
    """The part of a CaseBundle that the Stage 4 variant runners read."""

    case_id: str
    contextual_objects: list[Any]
    stage3_context: dict[str, Any]
    stage6: dict[str, Any]


def stored_arm(case_id: str, stored: dict[str, Any]) -> Arm:
    """Arm for a stored set of decision objects of a case that has no Stage 6 artifact of its own."""
    return Arm(case_id, stored["contextual_decision_objects"], {"artifact_sha256": stored["sha256"]},
               {"artifact_sha256": "not-generated"})


@dataclass(frozen=True)
class Design:
    experiment: str  # module name and result folder
    variants: tuple[tuple[str, str], ...]  # variant, prompt wording
    seeds: tuple[int, ...]
    cases: tuple[str, ...]

    @property
    def folder(self) -> Path:
        return RESULTS / self.experiment

    @property
    def axis(self) -> str:
        return self.experiment.upper()

    def path(self, case_id: str, variant: str, seed: int) -> Path:
        return self.folder / "records" / f"{case_id}__{variant}__seed-{seed}.json"

    def runs(self) -> list[tuple[int, str, str, str]]:
        """Seed, case, variant and prompt; compared conditions follow each other."""
        return [(seed, case, variant, prompt) for seed in self.seeds for case in self.cases
                for variant, prompt in self.variants]


ArmOf = Callable[[str, str, int], Any]  # case, variant and seed -> CaseBundle or Arm


async def _settled(work: Coroutine[Any, Any, Any]) -> Any:
    try:
        return await work
    except Exception:
        # The other worker may still be generating. Let it finish, so that its checkpoint is kept.
        others = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        await asyncio.gather(*others, return_exceptions=True)
        raise


def _payload(design: Design, case_id: str, variant: str, prompt: str, seed: int, records: list[Any],
             provenance: dict[str, Any]) -> dict[str, Any]:
    return {"experiment": design.experiment, "case_id": case_id, "variant": variant, "prompt": prompt, "seed": seed,
            "provenance": provenance, "records": [record.model_dump(mode="json") for record in records]}


def _isolated(design: Design, arm: Any, variant: str, prompt: str, seed: int) -> list[dict[str, Any]]:
    records, provenance = asyncio.run(_settled(generation._run_one_case_variant(
        ROOT, bundle=arm, axis=design.axis, variant_id=variant, repeat_index=seed, prompt_variant=prompt, seed=seed,
        runner_version=RUNNER_VERSION, results_dir=design.folder,
    )))
    return [_payload(design, arm.case_id, variant, prompt, seed, records, provenance)]


def _joint(design: Design, arms: list[Any], seed: int) -> list[dict[str, Any]]:
    """All cases of a seed run together, so that both slots stay busy."""
    records: list[Any] = []
    variant = generation.SEED_JOINT_VARIANT_ID
    checkpoint = functools.partial(generation._checkpoint_path, results_dir=design.folder)
    with (mock.patch.object(generation, "_checkpoint_path", checkpoint),
          mock.patch.object(generation, "_freeze_variant_records",
                            lambda *_, **result: records.extend(result["records"]) or design.folder)):
        asyncio.run(_settled(generation.run_single_agent_baseline(
            ROOT, arms, axis=design.axis, variant_id=variant, repeat_index=seed, seed=seed, runner_version=RUNNER_VERSION,
        )))
    provenance = {"single_agent_joint_three_lens": True, "cases_in_this_batch": [arm.case_id for arm in arms]}
    return [_payload(design, arm.case_id, variant, P1, seed, [r for r in records if r.case_id == arm.case_id], provenance)
            for arm in arms]


def lens_jobs(design: Design, arm_of: ArmOf) -> list[Job]:
    """One job for each case, variant and seed with the three isolated lenses."""
    def job(seed: int, case: str, variant: str, prompt: str) -> Job:
        return Job(f"{design.experiment} {case} {variant} seed {seed}", (design.path(case, variant, seed),),
                   lambda: _isolated(design, arm_of(case, variant, seed), variant, prompt, seed))

    return [job(*run) for run in design.runs()]


def joint_jobs(design: Design, arm_of: ArmOf) -> list[Job]:
    """One job for each seed with one agent that assesses the three lenses of every case at once."""
    (variant, _), = design.variants

    def job(seed: int) -> Job:
        return Job(f"{design.experiment} {variant} seed {seed}",
                   tuple(design.path(case, variant, seed) for case in design.cases),
                   lambda: _joint(design, [arm_of(case, variant, seed) for case in design.cases], seed))

    return [job(seed) for seed in design.seeds]


def replay(jobs: list[Job]) -> int:
    """Rebuild every input and derive the stored results again from the stored model outputs, without a server.

    The variant runners look up each output by a fingerprint of its complete input. A changed input would
    therefore need a new model call, which raises an error here.
    """
    def no_model(*_: Any, **__: Any) -> None:
        raise ValueError("No stored model output belongs to this input.")

    outputs = 0
    with (mock.patch.object(generation, "assert_llama_server_ready", lambda **_: None),
          mock.patch.object(generation.LlamaCppChatClient, "_invoke_structured", no_model),
          contextlib.redirect_stdout(None)):
        for job in jobs:
            for path, payload in zip(job.paths, job.generate(), strict=True):
                stored = load_frozen(path)
                if stored is None or {key: stored[key] for key in payload} != payload:
                    raise ValueError(f"The stored result is not reproduced: {path}")
                outputs += len(payload["records"])
    return outputs
