# Research Decisions

Status: DECIDED or OPEN. Only the researcher changes a status.
Each decision needs a date, a reason and, where relevant, a reference.

| ID | Decision | Status | Choice | Reason | Date | Needed before |
|----|----------|--------|--------|--------|------|---------------|
| D01 | Main scenario | DECIDED | Cross-subject UDA; few-shot optional | New subject needs no labeled data | 2026-11-26 | Stage 3 |
| D02 | Main classification task | OPEN | | | | Stage 3 |
| D03 | Additional dataset | OPEN | | | | Stage 3 (discuss with supervisor) |
| D04 | Canonical data source (GDF or MOABB) | DECIDED | Original GDF files | Verified on all 18 files in Stage 2 | 2026-11-29 | Stage 3 |
| D05 | Evaluation protocol (e.g. leave-one-subject-out) | OPEN | | | | Stage 3 |
| D06 | Target adaptation data and test data | OPEN | | | | Stage 3 |
| D07 | Source sessions used | OPEN | | | | Stage 3 |
| D08 | Epoch window relative to cue | DECIDED | 0.5-2.5 s after cue | Segment used by Ang et al. 2012, doi:10.3389/fnins.2012.00039 | 2026-11-29 | Stage 3 |
| D09 | Band-pass and notch filtering | DECIDED | 8-30 Hz zero-phase FIR per run; no extra notch | Mu and beta bands; keeps run gaps out of the filter | 2026-11-29 | Stage 3 |
| D10 | Artifact trials | DECIDED | Keep all trials with a rejected flag | Allows analysis with and without them | 2026-11-29 | Stage 3 |
| D11 | Primary metric | OPEN | | | | Stage 4 |
| D12 | Definition of "best strategy" and selector features | OPEN | | | | Stage 8 |

## Change log
- 2026-11-26: File created. D01 recorded.
- 2026-11-29: D04, D08, D09, D10 recorded.
