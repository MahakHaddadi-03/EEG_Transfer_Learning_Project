# EEG Transfer Learning Agent

## Status

Work in progress. The project has progressed beyond the initial setup and dataset inspection stages. Preprocessing, baseline models, transfer learning strategies, Selector approaches, and a LangGraph workflow have been implemented and evaluated to varying degrees.

The project currently evaluates BCI Competition IV Dataset 2a and OpenBMI separately. The Selector is implemented, but its results do not yet establish reliable improvement over a fixed transfer learning strategy.

Some experimental results require further verification because previously reported values do not fully match the currently available output summaries.

## Project overview

A LangGraph-based agent for automated transfer learning strategy selection in cross-subject EEG motor imagery classification.

The main research focus is whether an automatic Strategy Selector can use unlabeled information from a new subject to select a suitable transfer learning strategy and outperform a fixed strategy.

This is academic research, not clinical validation.

## Research question

For a new subject with no labeled data, can an automatic selector that recommends one transfer learning strategy per subject perform better than always using a single fixed strategy?

The main contribution is the **Strategy Selector**, not the classifier and not a chatbot.

## Environment

- Conda environment: `eeg-project`, Python 3.11
- Hardware: Intel Core i7-1065G7, 8 GB RAM, NVIDIA MX330 (2 GB VRAM)
- Main tools and libraries include MNE, MOABB, scikit-learn, PyTorch, pyriemann, and LangGraph.

## Data

### BCI Competition IV Dataset 2a

- 9 subjects
- 22 EEG + 3 EOG channels
- 250 Hz
- 2 sessions per subject: Session T and Session E
- Main classification task: left vs. right hand motor imagery

For the cross-session UDA evaluation, source subjects use Session T. The target subject's unlabeled Session T is used for adaptation, and Session E is reserved for final evaluation.

### OpenBMI

- 54 subjects
- 62 EEG channels
- 2 sessions
- Original sampling rate: 1000 Hz, resampled to 250 Hz in the current pipeline
- Main classification task: left vs. right hand motor imagery

OpenBMI is evaluated separately using its own session-specific protocol.

### Dataset handling

BCI IV-2a and OpenBMI are currently evaluated separately. Their raw EEG signals are not jointly pooled, and no cross-dataset generalization experiment has been completed.

PhysioNet MI was investigated as a possible additional dataset but is not part of the current evaluation.

Raw data must never be committed or modified. Keep raw data, processed data, and generated outputs separate.

## Implemented methods

The project includes:

- CSP + LDA baseline classification
- EEGNet baseline
- Euclidean Alignment (EA)
- Riemannian Alignment (RA)
- CORAL feature alignment
- Additional alignment and transfer learning strategy combinations
- Ridge-based Strategy Selector
- Boosting-based Strategy Selector
- Subject-wise Selector evaluation

The Selector uses subject-level information to predict or select a transfer learning strategy. Target test labels must only be used for final scoring, never for adaptation, Selector training, tuning, or strategy selection.

Current results do not establish that the learned Selector reliably outperforms fixed EA. The Selector remains an experimental component and its performance must be reported honestly.

## Agent workflow

The LangGraph workflow coordinates the project pipeline:

1. Input validation
2. Unlabeled target feature extraction
3. Strategy selection
4. Transfer learning strategy execution
5. Final evaluation
6. Result reporting and logging

LangGraph coordinates execution and records the workflow. It does not independently make scientific research-design decisions.

The researcher has exclusive authority over research decisions. The agent may analyze results, identify problems, investigate alternative methods, and make recommendations, but must not independently finalize research decisions.

## Interface

A Streamlit interface provides dataset and subject selection and access to the project workflow.

The available functionality should be interpreted according to the current implementation; planned or partially implemented features must not be presented as completed.

## Development and research direction

1. Project structure and environment check
2. Dataset inspection
3. Evaluation protocol and preprocessing
4. CSP + LDA baseline
5. EEGNet baseline
6. Transfer learning strategies, including EA, RA, and CORAL
7. Pilot evaluation of subject-dependent strategy performance
8. Strategy Selector implementation
9. Subject-wise Selector evaluation
10. OpenBMI evaluation
11. LangGraph workflow
12. Streamlit interface
13. Result verification and final analysis
14. Limited investigation of possible Selector improvements
15. Final documentation

The two datasets must retain their separate evaluation protocols. Cross-dataset Selector training is a possible future experiment, not an implemented or validated capability.

## Evaluation principles

- Use subject-wise splits; trials from one subject are not independent subjects.
- Never use target test labels for adaptation, Selector training, tuning, or strategy selection.
- Keep cross-subject, cross-session, and cross-dataset evaluation distinct.
- Treat Oracle selection only as a theoretical upper bound, not a deployable method.
- Do not change preprocessing or evaluation settings after inspecting target test results.
- Report per-subject results and uncertainty; avoid overstating improvements.

## Current limitations and open questions

- The Selector has not demonstrated reliable superiority over fixed EA.
- The definition of the best strategy and the most useful Selector features require further investigation.
- Previously reported result values need provenance checks against their source files, configurations, and execution records.
- BCI IV-2a and OpenBMI have not been jointly used to train a pooled Selector.
- Cross-dataset generalization has not been evaluated.
- The compatibility of PhysioNet MI with the current evaluation protocol was not established sufficiently for inclusion.
- Further Selector experiments should be limited, subject-wise, and approved by the researcher before implementation.

## Docs

- `docs/project_description.md` — project description and research scenario
- `docs/decisions.md` — research decisions, status, choice, reason, and date
- `AGENTS.md` — project-specific instructions and development rules