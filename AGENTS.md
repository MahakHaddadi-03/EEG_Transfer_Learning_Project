# AGENTS.md — Guidelines for AI agents working on this project

Read docs/project_description.md and docs/decisions.md before any task.

## Project

LangGraph-based intelligent agent for automated transfer learning strategy selection in cross-subject EEG motor imagery classification (BCI Competition IV Dataset 2a).

## Research question

For a new subject with no labeled data, can an automatic selector that recommends one transfer learning strategy per subject perform better than always using the single best fixed strategy?

The main contribution is the **Strategy Selector**, not the classifier and not a chatbot.

## Environment (Windows / VS Code / Conda)

- Conda environment: `eeg-project`, Python 3.11
- Hardware: Intel Core i7-1065G7, 8 GB RAM, NVIDIA MX330 (2 GB VRAM)
- **Do not create environments or install/upgrade packages without approval.**
- Verify installed package versions and PyTorch availability before running code.

## Data rules

- Primary dataset: BCI Competition IV Dataset 2a (9 subjects, 22 EEG + 3 EOG channels, 250 Hz, 2 sessions per subject).
- Additional dataset: NOT DECIDED — see `docs/decisions.md`.
- Classes used in experiments: NOT DECIDED — see `docs/decisions.md`.
- **Never assume** event codes, channel names, trial timings or label mappings. Verify them against the files and official documentation.
- **Never modify raw files.** Keep raw and processed data separate.
- Raw data lives under `data/raw/`; processed data under `data/processed/`; outputs under `outputs/` (folders kept, contents gitignored).

## Data leakage and evaluation

- Source-subject labels may be used for training.
- Target labels: used only for final evaluation. Never for training, adaptation, strategy selection or hyperparameter tuning.
- Unlabeled target data may be used only as defined by D06 in docs/decisions.md. While D06 is OPEN, do not use it.
- Evaluation is subject-wise. Trials of one subject are not independent subjects.
- The exact protocol is OPEN (D05). Do not decide it.
- Held-out test subjects never train or tune the Strategy Selector.
- The oracle uses target test results and is only an upper-bound reference.

## Scientific integrity

- No fabricated data properties, results or citations.
- Results on public datasets are not evidence of clinical effectiveness.
- LangGraph only orchestrates implemented and evaluated algorithms. An LLM must never invent labels, metrics or results.

## Permissions

- Never install or upgrade packages, download data, or move, overwrite or delete files without approval.
- Never commit without approval.
- Never edit docs/decisions.md. Only the researcher records decisions and changes their status. You may suggest options in chat.
- Work on one stage at a time and wait for approval.

## Working style

The researcher is learning Python, EEG processing and machine learning. For every task: explain the scientific purpose, the implementation, inputs and outputs, important code, tests, and uncertainties. Research decisions belong to the researcher.

- Explain in simple Persian; keep technical terms, code comments and file contents in English.

## File conventions

- Source code under `src/`
- Documentation under `docs/`