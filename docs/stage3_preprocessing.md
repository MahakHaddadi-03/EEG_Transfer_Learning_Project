# Stage 3: Preprocessing (BCI IV-2a)

Date: 2026-11-29. Settings: configs/preprocessing_bci2a.json. Decisions: docs/decisions.md.

## Pipeline (each file on its own)
1. Read the original GDF file (read-only).
2. Keep the 22 EEG channels; remove the 3 EOG channels by name.
3. Band-pass 8-30 Hz (zero-phase FIR, MNE firwin), separately for each segment between the 100-sample gaps.
4. Cut 0.5-2.5 s after the cue (500 samples).
5. Keep all trials and store a rejected flag (code 1023).

No normalisation, alignment or statistics shared between files or subjects.

## Output
data/processed/bci2a/<file>.npz (not tracked by Git):
- X: (288, 22, 500), microvolts, float32
- y: 0 left hand, 1 right hand, 2 foot, 3 tongue, -1 unlabeled (E files)
- rejected, run (0-5), trial_start_sample, cue_sample
- ch_names, sfreq, source_file, source_sha256, config_json, mne_version

Manifest: data/metadata/bci2a_preprocessing_manifest.csv

## Run
    python -m src.preprocessing --overwrite
    python -m tests.test_preprocessing

## Verification (real data, 2026-11-29)
- ALL CHECKS PASSED (synthetic checks and 18 files).
- Rejected counts match the Stage 2 inventory (488 in total).
- Largest absolute value per file: 31.71 to 98.42 microvolts.

## Limitations and open points
- True labels of the E files are not downloaded yet.
- Only Fz, C3, Cz, C4 and Pz are mapped to position names.
- The zero-phase filter also uses samples after each time point, so it is for offline analysis.
- Filter band and time window must not be changed based on target-subject test results.
- Open decisions: D02, D03, D05, D06, D07, D11, D12.
