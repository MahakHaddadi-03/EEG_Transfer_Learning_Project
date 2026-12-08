# Research Decisions

Status: DECIDED or OPEN. Only the researcher changes a status.

Each decision needs a date, a reason and, where relevant, a reference.

| ID | Decision | Status | Choice | Reason | Date | Needed before |
|----|----------|--------|--------|--------|------|---------------|
| D01 | Main scenario | DECIDED | Cross-subject UDA; few-shot optional | New subject needs no labeled data | 2026-11-26 | Stage 3 |
| D02 | Main classification task | DECIDED | Left vs right hand; 4-class on 2a only as secondary | Supervisor: auxiliary datasets lack feet and tongue | 2026-12-02 | Stage 3 |
| D03 | Additional dataset | DECIDED | OpenBMI (54 subjects) | Used as the second dataset in the current project; PhysioNet was investigated but not included in the current evaluation | 2026-12-08 | Dataset evaluation |
| D04 | Canonical data source (GDF or MOABB) | DECIDED | Original GDF files | Verified on all 18 files in Stage 2 | 2026-11-29 | Stage 3 |
| D05 | Evaluation protocol | DECIDED | Leave-one-subject-out (LOSO), UDA | Focus on cross-subject generalization | 2026-12-02 | Stage 3 |
| D06 | Target adaptation data and test data | DECIDED | For BCI IV-2a, adapt on the unlabeled Session T of the target subject and test on its Session E. The session difference must be reported. | Supervisor recommendation | 2026-12-03 | Stage 5 |
| D07 | Source sessions used | DECIDED | Session T only for BCI IV-2a | Simpler; E labels only for final evaluation | 2026-12-02 | Stage 3 |
| D08 | Epoch window relative to cue | DECIDED | 0.5-2.5 s after cue | Segment used by Ang et al. 2012, doi:10.3389/fnins.2012.00039 | 2026-11-29 | Stage 3 |
| D09 | Band-pass and notch filtering | DECIDED | 8-30 Hz zero-phase FIR per run; no extra notch | Mu and beta bands; keeps run gaps out of the filter | 2026-11-29 | Stage 3 |
| D10 | Artifact trials | DECIDED | Keep all trials with a rejected flag | Allows analysis with and without them | 2026-11-29 | Stage 3 |
| D11 | Primary metric | DECIDED | Accuracy is the primary metric. Balanced accuracy and Cohen's kappa are secondary. Report per-subject results and mean ± sample SD (ddof=1) across 9 BCI IV-2a subjects. | Researcher's choice | 2026-12-03 | Stage 4 |
| D12 | Definition of "best strategy" and selector features | OPEN | | | | Stage 8 |
| D13 | Rejected trials in modelling | DECIDED | Main analysis excludes trials flagged as rejected from training and test. Sensitivity analysis includes all trials in both training and test. The change in test-set composition must be reported. | Dataset annotations; prespecified before model evaluation | 2026-12-03 | Stage 4 |
| D14 | Stage 4 baseline configuration | DECIDED | Stage 4 uses zero-shot cross-subject, cross-session CSP+LDA, not UDA. Primary configuration: n_components=4, reg=None, rejected_policy=exclude. Sensitivity configurations: reg='oas' and rejected_policy=include. No configuration is selected based on target Session E results. | Researcher's choice; prespecified before sensitivity analysis | 2026-12-03 | Stage 4 |
| D15 | Dataset evaluation | DECIDED | BCI IV-2a and OpenBMI are evaluated separately using their respective protocols. | Their acquisition setups, channel configurations, and session protocols differ. | 2026-12-08 | Final evaluation |
| D16 | Cross-dataset Selector training | OPEN | Investigate pooled or dataset-aware Selector training using meta-features from BCI IV-2a and OpenBMI. | May increase the number of subjects available for Selector training, but dataset differences and unequal sample sizes may introduce domain bias. | 2026-12-08 | Further Selector experiments |
| D17 | Researcher authority over research decisions | DECIDED | The researcher makes and approves all scientific decisions. The agent may analyze results, identify problems, research alternatives, and recommend methods, but cannot independently finalize research decisions or change their status. | Separates research-design decisions from the agent's operational tasks, including runtime strategy selection. | 2026-12-08 | All stages |
| D18 | Further Selector improvement methods | OPEN | Candidate methods: relative-performance/ranking objective, conservative selection with abstention, meta-feature ablation, limited boosting, and uncertainty-aware selection. | Current results do not establish that the Selector reliably outperforms fixed EA. Candidate methods require limited subject-wise evaluation before adoption. | 2026-12-08 | Further Selector experiments |
| D19 | OpenBMI evaluation protocol | DECIDED | Source subjects use Session 1; the unlabeled Session 1 of the target subject is used for adaptation; target Session 2 is reserved for final evaluation. | Maintains a subject-wise evaluation protocol while separating target adaptation data from final test data. | 2026-12-08 | Final OpenBMI evaluation |
## Change log

- 2026-11-26: File created. D01 recorded.
- 2026-11-29: D04, D08, D09, D10 recorded.
- 2026-12-03: D06 and D11 finalized; D13 clarified; D14 added.
- 2026-12-08: D03 updated to OpenBMI to reflect the current dataset used in the project. D15 added to document separate dataset evaluation. D16 added as an open question about pooled Selector training. D17 added to clarify researcher authority over scientific decisions. D18 added to record candidate Selector improvement methods.
- 2026-12-08: D19 added to document the OpenBMI session-specific evaluation protocol.