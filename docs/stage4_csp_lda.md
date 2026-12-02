# Stage 4 — Zero-shot CSP + LDA baseline

## Purpose

This is a no-transfer reference model. It measures how well a classifier trained
on other people generalizes to a held-out person without using that person's
data for adaptation.

## Evaluation protocol

- LOSO over the nine BCI IV-2a subjects.
- In each fold, training data are Session T from the other eight subjects.
- Test data are Session E from the held-out subject.
- The held-out subject's Session T is not loaded by this baseline.
- Only left-hand (`0`) and right-hand (`1`) trials are included.
- Target Session E labels are used only to define the binary evaluation subset
  and calculate final metrics; they are never passed to `fit` or used to select
  a configuration.
- The pipeline is fitted separately inside every fold.

## Fixed primary model

`CSP(n_components=4, reg=None, log=True)` followed by default
`LinearDiscriminantAnalysis()` in one scikit-learn `Pipeline`.

## Prespecified sensitivity runs

The default command runs four configurations:

1. Exclude rejected trials, `reg=None` (primary).
2. Exclude rejected trials, `reg='oas'` (regularization sensitivity).
3. Include rejected trials, `reg=None` (trial-policy sensitivity).
4. Include rejected trials, `reg='oas'` (combined sensitivity).

No configuration is selected based on held-out Session E results.

## Metrics and outputs

Per subject: Accuracy, Balanced Accuracy, Cohen's Kappa, source/test trial
counts, class counts, and rejected-flag counts. Aggregate summaries report
the mean and sample standard deviation across subject folds.

Outputs are written to `outputs/stage4_csp_lda/` as one fold-results CSV and
one summary JSON per configuration.

## Source pooling caveat

The eight source subjects' trials are concatenated before fitting CSP.
Consequently, CSP's pooled covariance estimation is trial-count weighted:
a source subject contributing more retained trials contributes more to the
pooled estimate. The implementation records each source subject's retained
trial and class counts. It does not downsample subjects to equal sizes, because
that would discard usable data and introduce an additional sampling choice.
This weighting should be acknowledged as a limitation; an equal-subject
covariance estimator can be studied separately if needed.

## Important scope distinction

This baseline is **zero-shot cross-subject, cross-session** evaluation, not UDA.
It does not use unlabeled target data. Later UDA methods may use target Session T
only under the separately defined adaptation protocol.
