# Agent briefing: EEG transfer-learning project

Status date: 2026-12-08.

The researcher makes and approves all scientific and research-design decisions. These decisions are recorded in `docs/decisions.md`. The agent must not independently finalize research decisions or change their status.

Read `AGENTS.md`, `README.md`, and relevant files under `docs/` before making project changes. Explain concepts and findings in simple Persian. Keep code, documentation, commit messages, and file contents in English unless the researcher requests otherwise.

## 1. Project in one paragraph

This project investigates cross-subject motor imagery (MI) EEG classification using transfer learning (TL).

A model trained on some subjects may perform poorly on a new subject. TL strategies can reduce this subject-to-subject performance gap, but no single strategy is necessarily best for every subject.

The main research contribution is a **Strategy Selector** that uses information extracted from an unlabeled target subject to select a suitable TL strategy.

A LangGraph workflow coordinates the execution of the pipeline. It is not a chatbot and does not independently make scientific research decisions.

Main research question:

For a new subject with no labeled data, can an automatic selector that recommends one TL strategy per subject perform better than always using the single best fixed strategy?

This is academic research, not clinical validation. Negative or inconclusive results must be reported honestly.

## 2. Environment and working rules

- Operating system: Windows.
- Hardware: Intel Core i7-1065G7, 8 GB RAM, NVIDIA MX330 (2 GB VRAM).
- Project path: `E:\project-eeg-agent\EEG_Transfer_Learning_Project`
- Conda environment: `eeg-project`
- Python: 3.11
- Main libraries include MNE, MOABB, scikit-learn, PyTorch, LangGraph, and pyriemann.
- Prefer CPU execution and lightweight models when practical.
- Do not install or upgrade packages without explicit approval.

PowerShell commands should not use `&&`.

Use the established Conda command pattern when needed:

```powershell
$conda = "C:\Users\user\miniconda3\condabin\conda.bat"
& $conda run --no-capture-output -n eeg-project python -m ...
```

### Project safety rules

- Raw data are read-only.
- Never commit raw data, processed data, or generated outputs.
- `data/raw`, `data/processed`, and `outputs` are ignored by Git.
- Do not delete, move, overwrite, stage, stash, reset, commit, or push files without explicit approval.
- Do not download datasets without approval.
- Do not modify `docs/decisions.md` without explicit approval.
- Work in small, reviewable stages. Do not start the next stage before the researcher approves the current one.
- Inspect the working tree before proposing or making changes. Do not overwrite unrelated user changes.
- Do not assume the uploaded ZIP or an old project snapshot represents the current repository. Inspect the actual current files when available.

### How to work with the researcher

The researcher prefers practical execution over generic advice.

- When a task requires inspection, inspect the relevant code, configuration, logs, or documentation yourself if they are available.
- Do not merely say "the files should be checked" or "a decision should be added." Perform the inspection first, then report the evidence and provide the exact proposed change.
- If a file or repository is inaccessible, identify exactly what is missing and why it prevents verification.
- Give exact file paths, commands, and replacement text.
- Do not invent command outputs or claim that a test passed unless its output was observed.
- Before running commands that modify files, install packages, download data, or change Git state, obtain approval.
- Explain technical concepts in beginner-friendly Persian, but do not oversimplify scientific limitations.
- Avoid unnecessary code or unrelated improvements.

## 3. Scientific protocol and leakage rules

These rules are critical:

- Target-subject labels may only be used for final scoring.
- Target labels must never be used for adaptation, training, tuning, feature extraction for selection, or strategy selection.
- Held-out target subjects must never be included in Selector training.
- Use subject-wise splits. Trials from one subject are not independent subjects.
- Oracle selection is a theoretical upper bound only; it is not deployable.
- Do not change preprocessing or evaluation settings after inspecting target test results.
- Keep cross-subject, cross-session, and cross-dataset evaluation distinct.
- Report per-subject results and appropriate uncertainty.
- Do not claim statistical significance without an appropriate statistical test.
- Do not claim cross-dataset generalization merely because two datasets have been evaluated separately.

The researcher decides the scientific protocol. The runtime Selector may operationally choose a TL strategy according to its implemented logic; this does not give the agent authority to make research-design decisions.

## 4. Datasets

### 4.1 BCI Competition IV Dataset 2a

- 9 subjects.
- 2 sessions per subject: `T` and `E`.
- 22 EEG + 3 EOG channels.
- Sampling rate: 250 Hz.
- 288 trials per session.
- 4 original classes: left hand, right hand, feet, and tongue.
- Main classification task: left vs. right hand.
- Four-class evaluation may be reported as a secondary result.

The established BCI IV-2a protocol is:

- Source subjects use Session T.
- The target subject's unlabeled Session T is used for adaptation.
- Target Session E is reserved for final evaluation.
- The session difference must be reported.

Preprocessing details:

- Original GDF files are the canonical data source.
- 8–30 Hz zero-phase FIR filtering per run.
- Run gaps must not be filtered as continuous EEG.
- Epoch window: 0.5–2.5 seconds after the cue.
- Keep trials with a rejected flag.
- The primary modelling analysis excludes rejected trials; sensitivity analysis includes them according to D13.
- Do not normalize or share information across subjects in a way that causes leakage.

The preprocessing output historically contains:

- `X`
- `y`
- `rejected`
- `run`
- `trial_start_sample`
- `cue_sample`
- `ch_names`
- `sfreq`
- source hash
- preprocessing configuration

The BCI IV-2a label mapping used in the project is:

- 0: left hand
- 1: right hand
- 2: feet
- 3: tongue

### 4.2 OpenBMI

OpenBMI is the second dataset currently used in the project.

- 54 subjects.
- 2 sessions.
- 62 EEG channels.
- Original sampling rate: 1000 Hz.
- The current preprocessing pipeline resamples the data to 250 Hz.
- Main task: left vs. right hand motor imagery.

OpenBMI is evaluated separately from BCI IV-2a.

The current project history describes a session-wise evaluation using one session for source and target adaptation data and the other session for final target evaluation. The exact mapping of Session 1 and Session 2 to source, adaptation, and test must be checked against the current OpenBMI configuration and execution code before changing or documenting it as verified.

Do not infer the OpenBMI protocol from BCI IV-2a's T/E protocol.

Important distinctions:

- OpenBMI and BCI IV-2a are not currently pooled as raw EEG data.
- Their channel configurations and acquisition protocols differ.
- Separate evaluation on both datasets does not establish cross-dataset generalization.
- OpenBMI contributes a separate subject-wise evaluation, not automatic joint Selector training.

### 4.3 PhysioNet MI

PhysioNet MI was investigated as a possible additional dataset but is not included in the current BCI IV-2a + OpenBMI evaluation.

It has approximately 109 subjects and a different recording structure, including runs rather than the two-session structure used in BCI IV-2a.

Compatibility concerns included protocol differences, channel matching, run handling, and trial segmentation. Resampling alone does not make datasets compatible.

Do not state that PhysioNet was excluded for one definitive reason unless the researcher confirms it from the documented investigation.

It may be considered for a separate cross-run evaluation in future work.

## 5. Implemented methods and current research status

The project has progressed beyond the initial setup and preprocessing stages.

Methods implemented or investigated include:

- CSP + LDA baseline.
- EEGNet baseline.
- Euclidean Alignment (EA).
- Riemannian Alignment (RA).
- CORAL feature alignment.
- Additional combinations of covariance and feature alignment.
- Ridge-based Strategy Selector.
- Boosting-based Strategy Selector.
- Subject-wise Selector evaluation.
- Conservative selection with fallback to EA.
- LangGraph workflow and Streamlit interface.

Check the current source code and test results before claiming that any specific component is complete, validated, or available in the interface.

### Strategy Selector

The Selector is the main research contribution.

Ridge Regression and Boosting approaches have been investigated. Ridge Regression is a meta-selector; it is not the EEG trial classifier.

The Selector uses subject-level information to estimate or select a suitable strategy. It must not use target test labels.

Current evidence does not establish that the learned Selector reliably outperforms fixed EA. In some reported experiments, fixed EA performs better on average.

The Selector should remain an experimental component until its performance and limitations are fully analyzed.

### Result verification warning

There are discrepancies between previously reported result summaries and a later static audit of the available outputs.

For BCI IV-2a, earlier reports included a Ridge result around 71.0%, while a later audit reported approximately 68.8%.

For OpenBMI, earlier reports included an Oracle improvement over EA of approximately 2.5–2.6 percentage points, while a later audit reported a much smaller gap.

Do not choose one set of numbers or report them as final without tracing:

- Exact source files and output records.
- Experiment configuration.
- Subject-wise folds.
- Candidate strategy set.
- Code version and commit.
- Evaluation metric and aggregation method.

Never silently reconcile conflicting results.

## 6. Evaluation and Selector principles

- Use subject-wise evaluation.
- Keep the held-out target subject out of Selector training.
- Evaluate BCI IV-2a and OpenBMI separately unless a pooled experiment is explicitly approved.
- Report fixed EA as an important baseline.
- Compare the Selector against the best fixed strategy using the same evaluation protocol.
- Report per-subject outcomes, not only aggregate averages.
- Treat Oracle as an upper bound.
- Avoid claims that the Selector is superior unless supported by the results and statistical analysis.

Potential future Selector investigations include:

1. Relative-performance or ranking objectives.
2. Conservative selection with abstention and fallback to EA.
3. Meta-feature ablation.
4. Limited boosting with shallow models.
5. Uncertainty-aware selection.
6. Pooled or dataset-aware Selector training across BCI IV-2a and OpenBMI.
7. Meta-learning or domain adaptation for the Selector.

These are candidate experiments, not completed contributions. The researcher must approve which experiments to conduct.

## 7. LangGraph workflow and Streamlit interface

The LangGraph workflow coordinates the execution of the project pipeline.

The documented workflow has included stages such as:

1. Input validation.
2. Unlabeled target feature extraction.
3. Strategy selection.
4. Strategy execution.
5. Evaluation.
6. Reporting and logging.

The exact node names and current implementation must be checked in `src/agent_graph.py` before describing them as the current graph.

LangGraph is responsible for orchestration, execution flow, and record keeping. It does not independently decide scientific research questions or replace the researcher's judgment.

The Streamlit interface provides dataset and subject selection and access to the project workflow. Do not describe planned or partially implemented UI features as fully validated.

Target labels must remain isolated from all adaptation and selection steps. They may only be accessed for final scoring.

## 8. Research decisions

The authoritative research decisions are in `docs/decisions.md`.

The current decision log includes:

- Main scenario: cross-subject UDA, few-shot optional.
- Main task: left vs. right hand.
- OpenBMI as the second dataset.
- Original GDF files as the canonical BCI IV-2a data source.
- LOSO evaluation.
- BCI IV-2a target adaptation on unlabeled Session T and final test on Session E.
- BCI IV-2a source subjects use Session T.
- Epoch window and filtering decisions.
- Rejected-trial handling.
- Accuracy as the primary metric for BCI IV-2a, with balanced accuracy and Cohen's kappa as secondary metrics.
- BCI IV-2a and OpenBMI are evaluated separately.
- Cross-dataset Selector training remains an open research question.
- The researcher retains authority over all scientific decisions.

Do not use the older 2026-12-02 briefing as the authoritative source for current decisions. In particular, its provisional PhysioNet selection is outdated.

The OpenBMI session-specific protocol should be checked against the current implementation and documented decision record. Do not invent or silently change its session assignment.

## 9. Development status and next steps

The project has moved beyond the original Stage 1–3b plan. The old stage sequence in the initial briefing is historical, not the current development status.

Current work includes:

- BCI IV-2a preprocessing and baseline evaluation.
- EEGNet baseline.
- Transfer learning strategy experiments.
- OpenBMI preprocessing and separate evaluation.
- Ridge and Boosting Selector experiments.
- LangGraph workflow.
- Streamlit interface.
- Result verification and final documentation.

Before continuing development:

1. Inspect the actual current Git branch and working tree.
2. Read `AGENTS.md` and the current documentation.
3. Identify modified and untracked files before editing anything.
4. Trace conflicting experimental results to their source records.
5. Verify the OpenBMI session protocol against its configuration and code.
6. Identify incomplete tests and implementation gaps.
7. Propose one small next step and wait for approval before making changes.

Do not assume historical test counts or previously reported successful runs are still valid for the current repository.

## 10. Documentation and Git rules

Important documentation:

- `README.md` — project overview, status, methods, and development information.
- `docs/project_description.md` — research scenario and project description.
- `docs/decisions.md` — authoritative research decisions.
- `AGENTS.md` — project-specific instructions.

Before updating documentation, inspect the current implementation and preserve consistency between code, results, README, and decision records.

Do not add unverified results, unsupported claims, or speculative implementation details.

Do not commit or push without explicit approval.

## 11. How to report progress

For each task, report:

1. What files or evidence were inspected.
2. What was actually found.
3. What is complete, incomplete, or uncertain.
4. The exact proposed change or command.
5. Any scientific or technical risk.

Use documented facts. Verify dataset details. Do not invent results, citations, test outputs, or implementation status.

The researcher makes all scientific decisions. The agent supports the work through inspection, implementation after approval, testing, debugging, analysis, and precise documentation.