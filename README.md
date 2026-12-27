# Connecting Long-Horizon Cyber Foresight to Decision Support through Evidence-Bounded Multi-Agent Reasoning

This repository contains the forecasting and multi-agent decision-support pipeline for context-aware cyber foresight. It combines a Bayesian graph-based forecasting model with evidence-grounded critique, structured debate, contextual feasibility analysis, and deterministic decision synthesis.

![Framework Architecture](figure/CTI_Agent_Diagram.jpg)

![Multi-Agent Pipeline](figure/multi_agent_pipeline.png)

## Overview

The project has two main layers:

1. **Cyber foresight forecasting** — data preparation, B-MTGNN training, forecasting, and baseline evaluation.
2. **Multi-agent decision support** — a staged LangGraph pipeline that validates forecast interpretations against frozen evidence, evaluates candidate actions across multiple decision lenses, and produces evidence-grounded strategic reports.

The current forecasting contract contains **124 nodes** (26 Threat + 98 PMT) over the **2025–2027** horizon.

## Multi-Agent Pipeline

| Stage             | Role                                                                                             |
| ----------------- | ------------------------------------------------------------------------------------------------ |
| **Stage 0** | Canonical forecast migration, frozen evidence snapshots, deterministic retrieval                 |
| **Stage 1** | Independent Attack Feasibility and Defense Robustness critique                                   |
| **Stage 2** | Evidence-grounded structured debate and bounded Mediator adjudication                            |
| **Stage 3** | Deterministic Common Decision Object and KR/EU/US contextualization                              |
| **Stage 4** | Information-isolated Technical, Institutional/Regional, and Financial/Adoption evaluation        |
| **Stage 5** | Deterministic disagreement, evidence, and context-sensitivity diagnostics                        |
| **Stage 6** | Deterministic decision policy and evidence-grounded strategic report                             |
| **Stage 7** | Validation of robustness, architecture/cost and context; controlled comparisons and audits       |

The active decision pipeline ends at **Stage 6**. Stage 7 evaluates frozen outputs and is not another decision-making agent.

For agent contracts, artifact schemas, runtime details, validation rules, and experiment design, see [`Multi-Agent/README.md`](Multi-Agent/README.md).

## Repository Structure

- `PT_Extractor/` — extraction of the pertinent technologies of each attack, from which the graph of threats and technologies (`B-MTGNN/data/graph.csv`) was built.
- `Data_Preparation/` — raw-source processing and time-series feature extraction.
- `Dataset/` — integrated forecasting dataset.
- `B-MTGNN/` — Bayesian graph forecasting model and training pipeline.
- `Comparative_Evaluation/` — B-MTGNN and forecasting baseline evaluation.
- `Multi-Agent/` — Stage 0–7 implementation, frozen artifacts, and orchestration.
- `figure/` — framework figures used by the repository documentation.

`Multi-Agent/Lagacy/` contains the archived pre-redesign agent implementation and is not imported by the active pipeline. Its `inputs/` folder also holds the threat reports that a rebuild of Stage 0 reads.

The paper and `Multi-Agent/` use the term *pertinent mitigation technology* (PMT); the forecasting and data directories also write PT or PAT for the same technologies. NoP is the monthly number of publications, the publication signal of the current dataset, and NoM is the number of mentions, the signal of the original B-MTGNN study.

## Installation

Clone the repository. On Windows, the option below is required because some archived artifacts have paths of more than 260 characters.

```bash
git clone -c core.longpaths=true https://github.com/lab-axis/Cyber-Foresight-Multi-agent.git
```

The unified environment, B-MTGNN, and the active Multi-Agent pipeline are tested with **Python 3.11**.

For a single Python 3.11 environment covering the repository:

```bash
# Windows
py -3.11 -m venv .venv
.venv\Scripts\activate

# Linux/macOS
# python3.11 -m venv .venv
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

For module-level reproducibility, install only the dependencies required by the component you are running:

```bash
pip install -r B-MTGNN/requirements.txt
pip install -r Multi-Agent/requirements.txt
```

The historical data-preparation environment uses older scientific-package pins and should be run under **Python 3.8**:

```bash
# Windows
py -3.8 -m venv .venv-data
.venv-data\Scripts\activate

# Linux/macOS
# python3.8 -m venv .venv-data
# source .venv-data/bin/activate

python -m pip install --upgrade pip
pip install -r Data_Preparation/requirements.txt
```

## Forecasting

### Train B-MTGNN

```bash
cd B-MTGNN
python train.py --data ./data/sm_data.txt --save model/Bayesian/o_model.pt
```

This command uses the 138-month table and the checkpoint name of the original B-MTGNN study. The input and the checkpoint of the released 2025–2027 forecasts are described in [`B-MTGNN/README.md`](B-MTGNN/README.md).

For hyperparameter search:

```bash
python train_test.py
```

### Evaluate Forecasting Models

B-MTGNN:

```bash
cd Comparative_Evaluation/BMTGNN
python BMTGNN.py
```

Example baseline:

```bash
cd Comparative_Evaluation/Baselines/ARIMA
python ARIMA.py
```

Rolling-origin evaluation, interval calibration and gap intervals of the released forecasts (NumPy only; see `B-MTGNN/README.md`):

```bash
cd B-MTGNN
python rolling_origin_evaluation.py
python single_origin_calibration.py
python gap_intervals.py
```

The checkpoint of the released forecasts is `B-MTGNN/model/Bayesian/o_model.safetensors`. The B-MTGNN checkpoints of the comparative evaluation are included under `Comparative_Evaluation/BMTGNN/`, and the MTGNN checkpoint is under `Comparative_Evaluation/MTGNN/`.

## Multi-Agent Execution

Run the agent pipeline from `Multi-Agent/`.

### 1. Build Stage 0

The repository already includes the frozen Stage 0 snapshot, so this step is only required when rebuilding it from source. It stops if a snapshot with the given ID already exists:

```powershell
cd Multi-Agent
py -3 Stage0/cli.py build-stage0 --snapshot-date 2026-09-13 --snapshot-id stage0-2026-09-13-v4
```

### 2. Start the Local LLM Runtime

```powershell
.\Stage1\start_qwen38.ps1
```

The active runtime uses the pinned **Qwen3.8-27B Q6_K_L** GGUF through llama.cpp. The launcher supports environment overrides for machine-specific model/runtime paths; see the Multi-Agent documentation for details.

### 3. Run the Main Pipeline

```powershell
py -3 -m Pipeline.main
```

The main run is resumable and reuses compatible frozen artifacts and checkpoints automatically.

For a small critic smoke test:

```powershell
py -3 -m Pipeline.main --smoke-critics 3 --smoke-seed 202609131
```

The controlled comparisons, audits, and analyses of Stage 7 are listed with their commands in [`Multi-Agent/Stage7/README.md`](Multi-Agent/Stage7/README.md). Those that evaluate stored results need no LLM.

### Run the Multi-Agent Regression Suite

```powershell
cd Multi-Agent
py -3.11 -m pytest Stage0/tests Stage1/tests Stage2/tests Stage3/tests Stage4/tests Stage5/tests Stage6/tests Stage7/tests -q
```

## Data and Reproducibility

The repository includes the integrated dataset, forecasting inputs, model artifacts, frozen evidence snapshots, and staged multi-agent outputs required to reproduce the reported experiments.

Key locations:

- `Dataset/CT-0711-0125.csv` — integrated forecasting dataset.
- `B-MTGNN/data/` — model inputs and graph data.
- `B-MTGNN/model/Bayesian/rolling_origin/` — forecasts of the released model at 95 historical origins, with the evaluation results.
- `Data_Preparation/Operational_Indicators/` — external indicators of security practice and their comparison with publication counts.
- `Data_Preparation/Publication_Counts/` — yearly Crossref publication counts of mitigation technologies and threats.
- `Multi-Agent/Results/` — frozen Stage 0–7 artifacts and validation outputs.
- `Multi-Agent/Results/Stage7/report_passage_check/` — source support of every cited report passage and the corrected edition of the 21 reports.

The active pipeline uses immutable or content-addressed artifacts where applicable so downstream stages remain tied to exact upstream inputs rather than silently regenerating them.

## Further Documentation

The root README intentionally stays high level. Detailed implementation notes, experiment contracts, runtime profiles, stage-specific commands, and validation methodology are maintained in [`Multi-Agent/README.md`](Multi-Agent/README.md) and within the corresponding module directories.
