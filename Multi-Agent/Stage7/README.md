# Stage 7 — Agent-Layer Validation Harness

Stage 7 validates the agent layer over immutable Stage 1–6 outputs. The upstream B-MTGNN forecast/backbone is treated as a frozen input and is **outside the Stage 7 contribution boundary**. Stage 7 therefore does not score forecast accuracy, external threat convergence, temporal forecast validity, or backbone quality.

## Validation axes

Stage 7 covers three validation axes:

- **A — Robustness**: compare the frozen main result with two semantically equivalent prompt paraphrases on the fixed representative three-case subset.
- **B — Decision architecture and cost**: compare the active information-isolated contextual Stage 4 three-lens evaluation with one joint three-lens Stage 4 agent while holding the frozen Stage 1-3 chain and deterministic downstream policy fixed; report decision-policy dependence, available compute/runtime evidence, and the deployment-claim boundary separately.
- **C — Context contribution**: report observed jurisdiction sensitivity and compare the context-free Stage 3/4 path with the contextualized decision path while preserving scenario provenance. Because this comparison changes the contextual Stage 3/4 evidence and validation contract together with deployment context, it is reported as a contextualized-path contribution comparison rather than a single-factor causal estimate of deployment context.

Grounding and Mediator-fidelity semantic checks are internal integrity audits. They verify agent-layer claim/evidence behavior. Comparisons that isolate single components, and further audits, are listed under [Controlled comparisons and audits](#controlled-comparisons-and-audits).

### Statistical reporting

Confidence intervals for the A prompt-paraphrase, B architecture, and C contextualized-path comparison means use a **case-cluster bootstrap** rather than resampling the 18/21 scenario-comparison rows as independent observations. The bootstrap resamples case_id clusters with replacement and carries all jurisdiction/variant rows from each sampled case together. This preserves the point estimates while accounting for the dependence among KR/EU/US scenarios derived from the same Threat-PMT case. The frozen statistical contract uses 2,000 repetitions, seed 20260916, and a 95% interval.

## Commands

Run from `Multi-Agent/`:

```powershell
py -3 -m Stage7
py -3 -m Stage7 --with-llm-audits
py -3 -m Stage7 --run-decision-variants A,B,C
```

The expensive variant families execute sequentially, while each family uses exactly two workers against the existing two-slot llama.cpp runtime. All Stage 7 outputs are written under `Results/Stage7/`; Stage 1–6 artifacts are never overwritten.

The existing `--run-decision-variants B` command also performs the architecture seed-robustness check. Seed 42 reuses the frozen main isolated output and frozen joint baseline. Only seeds 43 and 44 generate new inference, and both isolated and joint jobs share the same global two-request limit so the existing two-slot parallelism is preserved. Seed-specific outputs are stored under the separate `B_SEED_ROBUSTNESS` axis and never overwrite the original B baseline.

The completed A prompt-robustness artifacts retain their frozen `stage7-decision-variant-runner-v1` identity. The B joint-three-lens baseline and C contextualized-path comparison use `stage7-decision-variant-runner-v3`. The B single-agent prompt explicitly preserves Stage 4's GENERAL-versus-DEPLOYMENT_SPECIFIC grounding contract so a contextual scenario label does not by itself promote a general evidence claim to deployment-specific direction.

## Controlled comparisons and audits

Each module below is run from `Multi-Agent/` as `py -3 -m <module> <option>`. The outputs are stored under `Results/Stage7/`; Stage 1–6 artifacts are never overwritten.

| Module | Contents | Options | Output |
|---|---|---|---|
| `Stage7.prompt_seed_robustness` | Canonical, evidence-first and decision-first prompts at seeds 42, 43 and 44 on the three-case subset | `--run`, `--report` | `prompt_seed_robustness/` |
| `Stage7.context_path_seed_robustness` | Context-free and contextualized decision path at seeds 42, 43 and 44 on the seven cases | `--check`, `--run`, `--report` | `context_path_seed_robustness/` |
| `Stage7.jurisdiction_shared_evidence` | Institutional/Regional lens on identical evidence records with an unspecified, KR, EU or US jurisdiction (three cases, three seeds, 36 assessments) | `--check`, `--run`, `--report` | `jurisdiction_shared_evidence/` |
| `Stage7.mediator_ablation` | Critic post-assessments without the Mediator: six matched one-round cases and a separate one-round comparison for Brute Force; blinded audit of 14 critic comparisons (229 claims) and a check of the auditor on six clean/corrupted claim pairs | `--check`, `--run`, `--report`, `--error-injection` | `mediator_ablation/` |
| `Stage7.lens_grounding_scope_audit` | Structural check of the 149 directional claims in the 63 lens assessments, audit of the 58 unique claims, and two scope-corruption controls | `--inventory`, `--audit`, `--report` | `lens_grounding_scope/` |
| `Stage7.policy_flip_diagnostics` | Replay of the lens stances at seeds 42, 43 and 44 under the declared decision policies | none | `lens_grounding_scope/policy_flip_summary.json` |
| `Stage7.decision_evidence_controls` | Policy-matched single-LLM control (21 scenarios, three seeds) and removal of the single `technical_enablement` record in the seven KR scenarios | `--prepare`, `--matched`, `--perturb`, `--report`, `--all`, `--self-test`; `--seeds` | `decision_evidence_controls/` |
| `Stage7.external_reference_comparison` | Direct single-LLM baseline (21 scenarios, three seeds), lookup in the 153 safeguards of CIS Controls v8.1, and audit of the 42 paired reports and of the lookup results | `--prepare`, `--baseline`, `--audit`, `--summary`, `--all`, `--self-test`; `--seeds`, `--cis-html` | `external_reference_comparison/` |
| `Stage7.report_integrity_audit` | Existence of the cited evidence identifiers in the 42 pipeline and baseline reports at seed 42, and replay of the decision policy | `--all`, `--self-test` | `report_integrity_audit/` |
| `Stage7.forecast_link_counterfactual` | Original and time-reversed PMT forecast passed through the agent layer (seven cases, three seeds) | `--check`, `--run`, `--report` | `forecast_link_counterfactual_controlled/` |

`Stage1/run_attack_functional_control.py` is a paired synthetic control of the Attack Feasibility Critic: the same incident-trend record is assessed with an increasing and with a decreasing threat forecast. Its output is stored in `Results/Stage1/functional_controls/attack_directionality/`; `--dry-run` prepares the inputs without inference.

The options `--check`, `--inventory`, `--report`, `--summary` and `--self-test`, the module `Stage7.policy_flip_diagnostics` and `Stage7.report_integrity_audit --all` need no LLM. `--prepare` freezes the inputs of a comparison, also without inference; the CIS Controls Navigator is downloaded once or read from a saved copy (`--cis-html`). The remaining options reuse completed results and request only missing ones. The audits of the Mediator comparison, of the lens claims and of the paired reports use Gemma 4 31B (Q6_K_L) as an independent model; the model file is pinned in `Stage7/download_gemma4.py`, and `Stage7/gemma_server.py` switches the llama.cpp server for the audit.

## Validation boundary

- The Stage 0 forecast and B-MTGNN backbone are frozen upstream inputs, not contributions evaluated by Stage 7.
- Stage 7 does not claim external forecast accuracy, model-unseen temporal forecasting validity, 26-threat forecast generalization, or backbone superiority.
- The evaluation target is the transformation from frozen forecast/evidence inputs into evidence-bounded, context-aware strategic decisions.
- `D_lens` remains descriptive within-scenario lens dispersion only; it is not predictive uncertainty.
- Grounding and Mediator semantic verifiers are auxiliary integrity checks, not human ground truth.
- The contextual experiment uses the frozen KR/EU/US scenarios under one CIS IG2 reference-enterprise profile; it does not establish worldwide or organization-level field validity.
- Stage 7 never collapses the three axes into a single validity score.

## Reproducibility

Variant artifacts are content-addressed and bound to exact source Stage 3/Stage 6 hashes, prompt hashes, structured-output schemas, runtime configuration, and runner identity. Completed LLM assessments are preserved byte-for-byte at the assessment level whenever only axis/path/statistical-reporting metadata is re-frozen; assessment hashes remain the integrity anchor.

## Analyses of the stored results

Three modules evaluate stored results without inference. They read the frozen Stage 3 and Stage 6 artifacts and the Stage 7 variant files, check their hashes or contents, and write one directory each under `Results/Stage7/`. None of them changes an upstream artifact.

| Module | Contents | Output |
|---|---|---|
| `Stage7.case_cluster_statistics` | Agreement at seed 42 with one case omitted at a time and with the exactly enumerated case bootstrap; exact within-case permutation tests of the conditions that were run with seeds 42, 43 and 44 | `case_cluster_statistics/summary.json` |
| `Stage7.policy_gate_analysis` | Recommendations that change when one critical gate is bypassed; adoption-only and equal-weight alternatives; recurrence of stances between seeds; the loss ratios for which the two-gate rule is optimal | `policy_gate_analysis/summary.json` |
| `Stage7.report_passage_check` | Source support of all 369 cited passages in the 21 strategic reports, with the corrected wording of 68 passages | `report_passage_check/` |

```powershell
py -3 -m Stage7.case_cluster_statistics
py -3 -m Stage7.policy_gate_analysis
py -3 -m Stage7.report_passage_check
```

`Results/Stage7/report_passage_check/` contains the rubric (`rubric.md`), one row per cited passage with its cited records, verdict, quotation and, where applicable, corrected wording (`passages.csv`), the corrected edition of the reports (`corrected_reports.md`) and a summary. The module verifies that no cited passage is missing, that every citation resolves, that every quotation occurs in a cited record and that the corrected edition differs from the archived reports only at the listed places. The verdicts state whether a passage says what its records say; they do not assess the records or the recommendations.

## Repeated-run experiments

Six modules repeat Stage 1, 2 or 4 under one changed condition. Each run is stored once with a hash of its content, failed attempts are logged and repeated with the same input and seed, and `--check` rebuilds the inputs and derives the stored results again from the stored model outputs. `Stage7.condition_runs` holds the shared runner and `Stage7.condition_statistics` the exact permutation and sign-flip tests.

| Module | Comparison | Runs |
|---|---|---:|
| `Stage7.main_case_seed_robustness` | Seven main cases at seeds 42-46; reference for the next two modules | 35 |
| `Stage7.mediator_decision_ablation` | Decision objects with and without the Mediator output, seeds 42-46 | 35 |
| `Stage7.prompt_remaining_cases` | Two prompt paraphrases on the four cases outside the representative subset, seeds 42-44 | 24 |
| `Stage7.publication_trend_correction` | Stage 1 to 4 with the original and with the corrected publication counts of four technologies, seeds 42-46 | 120 |
| `Stage7.empirical_trend_evidence` | Attack critic with and without an external empirical record of the same modality as the forecast, eight threats, seeds 42-44 | 48 |
| `Stage7.extension_cases` | Eight further threat-mitigation relations with isolated lenses and with one joint agent, seeds 42-44 | 56 |

```powershell
py -3 -m Stage7.extension_cases --check
py -3 -m Stage7.extension_cases --run-critiques
py -3 -m Stage7.extension_cases --run-lenses
py -3 -m Stage7.extension_cases --report
```

`Stage7.publication_trend_correction` has the same options. The other modules have `--check`, `--run` and `--report`. Critic and critique runs need the one-slot server and lens runs the two-slot server, each with 131,072 tokens in total. Rebuilding the inputs needs Python 3.12 or later, because floating-point sums differ in the last digit in earlier versions.

`Stage7.case_separation` needs no inference. It compares the recommendations of runs of the same case with those of runs of different cases over the 15 cases at seeds 42-44, tests the difference by permuting the runs among the cases, and writes `case_separation/summary.json`:

```powershell
py -3 -m Stage7.case_separation
```

For the six modules above, each folder `Results/Stage7/<module>/` contains `summary.json`, one file per run (`records/`, `critic_records/`, `upstream_records/`), the decision objects that the module builds, the stored model outputs (`variant_checkpoints/`, `upstream/`) and, where attempts failed, `failed_attempts.jsonl`. The published findings on the extension cases are in `extension_cases/literature.csv`, the incident counts in `empirical_trend_evidence/incident_counts.json` and the publication counts in `Data_Preparation/Publication_Counts/`.
