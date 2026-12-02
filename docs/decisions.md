# Research Decisions

Status: DECIDED or OPEN. Only the researcher changes a status.
Each decision needs a date, a reason and, where relevant, a reference.

| ID | Decision | Status | Choice | Reason | Date | Needed before |
|----|----------|--------|--------|--------|------|---------------|
| D01 | Main scenario | DECIDED | Cross-subject UDA; few-shot optional | New subject needs no labeled data | 2026-11-26 | Stage 3 |
| D02 | Main classification task | DECIDED | Left vs right hand; 4-class on 2a only as secondary | Supervisor: auxiliary datasets lack feet and tongue | 2026-12-02 | Stage 3 |
| D03 | Additional dataset | DECIDED (provisional) | PhysioNet MI (109 subjects), after compatibility check | Supervisor recommendation; more subjects for selector | 2026-12-02 | Stage 3 |
| D04 | Canonical data source (GDF or MOABB) | DECIDED | Original GDF files | Verified on all 18 files in Stage 2 | 2026-11-29 | Stage 3 |
| D05 | Evaluation protocol | DECIDED | Leave-one-subject-out (LOSO), UDA | Focus on cross-subject generalization | 2026-12-02 | Stage 3 |
| D06 | Target adaptation data and test data | DECIDED | For UDA, adapt on the unlabeled Session T of the target subject and test on its Session E. The session difference must be reported. | Supervisor recommendation | 2026-12-03 | Stage 5
| D07 | Source sessions used | DECIDED | Session T only | Simpler; E labels only for final evaluation | 2026-12-02 | Stage 3 |
| D08 | Epoch window relative to cue | DECIDED | 0.5-2.5 s after cue | Segment used by Ang et al. 2012, doi:10.3389/fnins.2012.00039 | 2026-11-29 | Stage 3 |
| D09 | Band-pass and notch filtering | DECIDED | 8-30 Hz zero-phase FIR per run; no extra notch | Mu and beta bands; keeps run gaps out of the filter | 2026-11-29 | Stage 3 |
| D10 | Artifact trials | DECIDED | Keep all trials with a rejected flag | Allows analysis with and without them | 2026-11-29 | Stage 3 |
| D11 | Primary metric | DECIDED | Accuracy is the primary metric. Balanced accuracy and Cohen's kappa are secondary. Report per-subject results and mean ± sample SD (ddof=1) across 9 subjects. | Researcher's choice | 2026-12-03 | Stage 4
| D12 | Definition of "best strategy" and selector features | OPEN | | | | Stage 8 |
| D13 | Rejected trials in modelling | DECIDED | Main analysis excludes trials flagged as rejected from training and test. Sensitivity analysis includes all trials in both training and test. The change in test-set composition must be reported. | Dataset annotations; prespecified before model evaluation | 2026-12-03 | Stage 4
| D14 | Stage 4 baseline configuration | DECIDED | Stage 4 uses zero-shot cross-subject, cross-session CSP+LDA, not UDA. Primary configuration: n_components=4, reg=None, rejected_policy=exclude. Sensitivity configurations: reg='oas' and rejected_policy=include. No configuration is selected based on target Session E results. | Researcher's choice; prespecified before sensitivity analysis | 2026-12-03 | Stage 4
## Change log
- 2026-11-26: File created. D01 recorded.
- 2026-11-29: D04, D08, D09, D10 recorded.
- 2026-12-03: D06 and D11 finalized; D13 clarified; D14 added.
