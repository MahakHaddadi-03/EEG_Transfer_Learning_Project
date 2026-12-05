"""Unsupervised alignment methods: Euclidean Alignment (EA) and CORAL.

Pure NumPy functions with NO knowledge of datasets, subjects or labels.
Functions here never receive class labels, so they cannot use them.

EA   (He & Wu, 2020): aligns the mean spatial covariance of each subject to
     the identity. Works on trials X of shape (n_trials, n_channels, n_samples).
CORAL (Sun et al., 2016): aligns the second-order statistics (covariance) of
     source features to those of the target features. Works on feature
     matrices of shape (n_samples, n_features).
"""

from __future__ import annotations

import numpy as np


def _symmetric_power(matrix: np.ndarray, power: float, eps: float) -> np.ndarray:
    """matrix**power for a symmetric positive semi-definite matrix.

    Eigenvalues below eps * (largest eigenvalue) are raised to that floor, so
    nearly singular covariances do not blow up.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    sym = (matrix + matrix.T) / 2.0
    values, vectors = np.linalg.eigh(sym)
    floor = eps * max(float(values.max()), np.finfo(np.float64).tiny)
    values = np.maximum(values, floor)
    return (vectors * values**power) @ vectors.T


def euclidean_reference(X: np.ndarray, *, eps: float = 1e-10) -> np.ndarray:
    """Mean trial covariance R = mean_i (X_i X_i^T / n_samples).

    X: (n_trials, n_channels, n_samples). Returns (n_channels, n_channels).
    Trials are band-passed (zero mean), so no centering is applied.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[0] == 0:
        raise ValueError("X must have shape (n_trials > 0, n_channels, n_samples)")
    n_samples = X.shape[2]
    covs = np.einsum("tcs,tds->tcd", X, X) / n_samples
    reference = covs.mean(axis=0)
    # Fails early if the reference is not usable (e.g. NaN input).
    if not np.isfinite(reference).all():
        raise ValueError("reference matrix contains NaN or infinite values")
    return reference


def euclidean_align(X: np.ndarray, reference: np.ndarray, *, eps: float = 1e-10) -> np.ndarray:
    """Apply EA: X_aligned = R^(-1/2) X for every trial. Returns float32."""
    whitener = _symmetric_power(reference, -0.5, eps)
    aligned = np.einsum("cd,tds->tcs", whitener, np.asarray(X, dtype=np.float64))
    return aligned.astype(np.float32)


def coral_matrix(
    F_source: np.ndarray, F_target: np.ndarray, *, reg: float = 0.1, eps: float = 1e-10
) -> np.ndarray:
    """CORAL transform A = Cs^(-1/2) Ct^(1/2); aligned source = F_source @ A.

    Cs and Ct are feature covariances, each shrunk toward a scaled identity:
    C + reg * trace(C)/d * I. `reg` is a fixed constant chosen before looking
    at any result (it must not be tuned on target labels).
    """
    F_source = np.asarray(F_source, dtype=np.float64)
    F_target = np.asarray(F_target, dtype=np.float64)
    if F_source.ndim != 2 or F_target.ndim != 2 or F_source.shape[1] != F_target.shape[1]:
        raise ValueError("feature matrices must be 2-D with the same number of columns")
    if min(len(F_source), len(F_target)) < 2:
        raise ValueError("need at least two samples to estimate a covariance")
    if reg < 0:
        raise ValueError("reg must be >= 0")

    def shrunk_cov(F: np.ndarray) -> np.ndarray:
        cov = np.cov(F, rowvar=False)
        d = cov.shape[0]
        return cov + reg * (np.trace(cov) / d) * np.eye(d)

    cs, ct = shrunk_cov(F_source), shrunk_cov(F_target)
    return _symmetric_power(cs, -0.5, eps) @ _symmetric_power(ct, 0.5, eps)
