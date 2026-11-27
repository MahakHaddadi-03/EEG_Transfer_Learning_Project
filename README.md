# EEG Transfer Learning Agent

## Status
Work in progress: Stage 1 (project structure and environment check).
No preprocessing, models, Strategy Selector or LangGraph workflow is implemented yet.
The description below states the project goal.

LangGraph-based intelligent agent for automated transfer learning strategy selection in cross-subject EEG motor imagery classification (BCI Competition IV Dataset 2a).

## Research question

For a new subject with no labeled data, can an automatic selector that recommends one transfer learning strategy per subject perform better than always using the single best fixed strategy?

The main contribution is the **Strategy Selector**, not the classifier and not a chatbot.

## Environment

- Conda environment: `eeg-project`, Python 3.11
- Hardware: Intel Core i7-1065G7, 8 GB RAM, NVIDIA MX330 (2 GB VRAM)

## Data

Primary dataset: BCI Competition IV Dataset 2a (9 subjects, 22 EEG + 3 EOG channels, 250 Hz, 2 sessions per subject).

Raw data is never committed and never modified. Keep raw and processed data separate.

## Development order

1. Project structure and environment check
2. Dataset inspection
3. Evaluation protocol and preprocessing
4. CSP + LDA
5. EEGNet
6. Euclidean Alignment
7. CORAL
8. Pilot check: does the best strategy really differ between subjects?
9. Strategy Selector
10. Subject-wise evaluation
11. Optional: few-shot, ensembles
12. LangGraph orchestration
13. Final analysis and documentation

Each stage must be tested and approved before the next one starts.

## Docs

- `docs/project_description.md` — project description and scenario
- `docs/decisions.md` — research decisions (status, choice, reason, date)