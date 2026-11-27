# Project Description

## Title
Design and Implementation of a LangGraph-Based Intelligent Agent for Automated Transfer
Learning Strategy Selection in Cross-Subject EEG Motor Imagery Classification

## Research Question
For a new subject with no labeled data, can an automatic selector that recommends one
transfer learning strategy per subject perform better than always using the single best
fixed strategy?

The main contribution is the Strategy Selector, not the classifier and not a chatbot.
"Easier handling of new subjects" must be measured: classification performance without
target labels, and computational cost compared with running every strategy.
A negative or inconclusive result is a valid result and must be reported.

## Scenario
- Main: Cross-Subject Unsupervised Domain Adaptation (UDA).
  - Source subjects: labeled data.
  - Target subject: unlabeled data may be used for adaptation, only as defined in
    docs/decisions.md.
  - Target labels: used only for final evaluation. Never for training, adaptation,
    strategy selection or hyperparameter tuning.
- Optional later extension: few-shot supervised adaptation, with calibration trials
  kept separate from test trials.
- Cross-subject, cross-session and cross-dataset evaluation are different settings.

## Data
- Primary: BCI Competition IV Dataset 2a
  (9 subjects, 22 EEG + 3 EOG channels, 250 Hz, 2 sessions per subject;
  left hand, right hand, both feet, tongue).
- Additional dataset: NOT DECIDED (needed because 9 subjects are too few to train
  a reliable selector).
- Classes used in experiments: NOT DECIDED (see docs/decisions.md).
- Never assume event codes, channel names, trial timings or label mappings. Verify them
  against the files and official documentation.
- Never modify raw files. Keep raw and processed data separate.

## Methods (planned, added one stage at a time)
- Baselines without transfer: CSP + LDA, then EEGNet.
- UDA strategies: no adaptation, Euclidean Alignment, CORAL.
  DANN only if time and hardware permit.
- Fine-tuning belongs only to the few-shot extension.
- Selector: lightweight and interpretable (decision tree, gradient boosting).
  Random Forest is not the main selector.
- Ensembles only with a clear experimental justification. Keep strategy selection,
  classifier ensembles and transfer learning ensembles separate.
- LangGraph only orchestrates implemented and evaluated algorithms. An LLM must never
  invent labels, metrics or results.

## Evaluation
- Subject-wise splits. Trials of one subject are not independent subjects.
- Compare: no transfer, each fixed strategy, the selector, and an oracle.
  The oracle uses target test results, so it is only an upper-bound reference.
- Report per-subject and aggregate results, plus computational cost.

## Supervisor Recommendations (research directions, not mandatory)
Boosting methods; ensemble methods; transfer learning ideas from computer vision,
adapted with justification; lightweight models for resource-constrained devices.

## Environment and Constraints
- Windows, VS Code, Conda environment `eeg-project`, Python 3.11.
- Intel Core i7-1065G7, 8 GB RAM, NVIDIA MX330 (2 GB VRAM).
- Do not create environments or install or upgrade packages without approval.
- Verify installed package versions and PyTorch availability.

## Development Order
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

## Working Style
The researcher is learning Python, EEG processing and machine learning. For every task:
explain the scientific purpose, the implementation, inputs and outputs, important code,
tests, and uncertainties. Research decisions belong to the researcher.

## Scientific Integrity
No fabricated data properties, results or citations. Results on public datasets are not
evidence of clinical effectiveness.
