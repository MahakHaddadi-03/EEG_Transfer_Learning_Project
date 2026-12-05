# Agent briefing: EEG transfer-learning project

Status date: 2026-12-02. The researcher (Mahak) decides all research choices and records them in docs/decisions.md. Read AGENTS.md and docs/ first. Explain in simple Persian; code and file contents in English.

## 1. Project in one paragraph
Cross-subject motor imagery (MI) EEG classification. A model trained on some subjects usually works worse on a new subject. Transfer learning (TL) methods reduce this gap, but no single method is best for everyone. The main contribution is a **strategy selector** that looks at unlabeled data of a new subject and picks a TL strategy. A LangGraph workflow will coordinate the final pipeline. The question: does automatic selection beat one fixed strategy for all subjects? Negative results must be reported honestly. This is academic research, not clinical validation.

## 2. Environment and rules
- Windows laptop, i7-1065G7, 8 GB RAM, MX330 2 GB. Prefer CPU, small models.
- Project: E:\project-eeg-agent\EEG_Transfer_Learning_Project. Conda env `eeg-project`, Python 3.11, MNE 1.13.2, MOABB 1.7.2, scikit-learn, PyTorch, LangGraph, pyriemann installed. Do not install or upgrade packages without asking.
- PowerShell: no `&&`; run with `& $conda run --no-capture-output -n eeg-project python -m ...` where `$conda = "C:\Users\user\miniconda3\condabin\conda.bat"`.
- Never edit docs/decisions.md, commit, move/delete files, or download data without approval. One stage at a time.
- Raw data are read-only. data/raw, data/processed and outputs are ignored by Git.

## 3. Leakage rules (critical)
- Target-subject labels only for final scoring. Not for adaptation, training, tuning or selection.
- Held-out subjects never train the selector. Subject-wise splits only. Trials of one subject are not independent samples.
- Oracle selection is an upper bound only.
- Do not change filter, window or other settings after seeing target test results.
- Cross-subject, cross-session and cross-dataset evaluation are different and must not be mixed.

## 4. Data: BCI IV-2a (verified in Stage 2)
- 9 subjects, 2 sessions each: `T` (first day) and `E` (second day). 22 EEG + 3 EOG channels, 250 Hz, 288 trials per session (6 runs x 48), 72 per class in T and E.
- Cue 2 s after trial start; codes: 768 trial start, 769-772 left/right/foot/tongue, 783 unknown cue (E files), 1023 rejected trial, 32766 new run. Rejected: 488 of 5184 (A02E 5 ... A06E 73).
- Runs are separated by 100 samples with the minimum value on all channels (MNE does not give NaN). A04T has a short EOG block and 7 run markers.
- MNE types the EOG channels as EEG: exclude by name (EOG-left, EOG-central, EOG-right).
- True labels of E files: data/raw/BCI_IV_2a_labels/*.mat, variable `classlabel` (288,1) values 1-4, 72 each; the T files also have .mat labels. Converted to 0-3: 0 left, 1 right, 2 foot, 3 tongue.

## 5. What is done
| Stage | Content | Status |
|---|---|---|
| 1 | Structure, environment, Git, AGENTS.md | done, committed |
| 2 | src/data_loading.py, tests, notebook, inventory CSV, figures | done, real-data test passed (18 files) |
| 3 | src/preprocessing.py + configs/preprocessing_bci2a.json + tests | done, ALL CHECKS PASSED on 18 files, committed |
| 3b | src/labels.py + tests/test_labels.py (true labels) | written and tested on synthetic data; real-data test pending |

Preprocessing output (data/processed/bci2a/<file>.npz): X (288, 22, 500) microvolts float32; y (0-3, or -1 for E in the file); rejected; run (0-5); trial_start_sample; cue_sample; ch_names; sfreq; source hash; config. Settings: 22 EEG channels, 8-30 Hz zero-phase FIR per run segment (gaps excluded), window 0.5-2.5 s after cue, all trials kept with a rejected flag, nothing normalized or shared between subjects. `labels.load_session(stem)` returns X with true labels (for T it checks .mat labels equal GDF labels).

## 6. Decisions
Decided earlier (committed): D01 cross-subject UDA; D04 original GDF files; D08 0.5-2.5 s after cue (Ang et al. 2012); D09 8-30 Hz per run, no extra notch; D10 keep rejected trials with a flag.

From the supervisor's answer (2026-12-02), to be recorded by the researcher in docs/decisions.md:
- D02: left vs right hand as the main task; 4-class on 2a only as a secondary result.
- D03: PhysioNet MI (109 subjects) as second dataset, provisional until a compatibility check.
- D05: leave-one-subject-out (LOSO), UDA.
- D06: adapt on the unlabeled session T of the target subject, test on its session E. Session difference therefore enters the result and must be reported.
- D07: source subjects use session T only (researcher's choice).

Still open: D11 primary metric (Stage 4), D12 definition of "best strategy" and selector features (Stage 8).

## 7. Questions asked to the supervisor
1. Classes: which to use, given other datasets (e.g. Cho2017) only have left/right. Answer: left/right.
2. Second dataset: Cho2017 or PhysioNet. Answer: PhysioNet MI (109 subjects, more noise and variety, good for robustness). Resample before combining (2a 250 Hz, PhysioNet 160 Hz).
3. Source of unlabeled adaptation data. Answer: adapt on session T, test on session E.
Follow-ups the researcher may still ask: confirm "adapt only on T, test only on E" and that session difference is reported; PhysioNet has no second session, so adaptation and test will come from two separate parts of the subject's runs (researcher agreed).

## 8. Plan and current step
Order: Stage 3b labels real-data test and commit -> Stage 4 CSP + LDA baseline (no TL) -> EEGNet baseline -> EA -> CORAL -> optional few-shot fine-tuning/DANN -> PhysioNet compatibility and preprocessing -> selector (boosting/decision tree, not Random Forest as main) -> subject-wise evaluation -> optional ensemble -> LangGraph -> final analysis.

**Current step:** the researcher runs `python -m tests.test_labels` on the real data (expect "ALL CHECKS PASSED (18 sessions)"), then commits src/labels.py and tests/test_labels.py. Next: Stage 4 plan (left/right, source T of other subjects, adaptation data = target T without labels, test = target E, metrics to decide in D11: accuracy and Cohen's kappa suggested).

## 9. Known limits and open points
- E-file label order is assumed equal to trial order (verified only on T files).
- Only Fz, C3, Cz, C4, Pz have position names in the GDF headers.
- Only 9 subjects in 2a: selector reliability must be evaluated honestly; PhysioNet needs channel matching (22 vs 64), resampling, and has few trials per class (about 23, to be verified).
- Zero-phase filtering is offline-only.
- With T for adaptation and E for test, accuracy may drop because of the day difference.

## 10. How to work with the researcher
Small steps, plan before code, explain concepts simply, no unrequested extra code, review every command, ask her to run tests and send the full output. Use documented facts only; verify dataset details; do not invent results or citations.
