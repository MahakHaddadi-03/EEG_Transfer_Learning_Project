def euclidean_align(X: np.ndarray, reference: np.ndarray, *, eps: float = 1e-10) -> np.ndarray:
    """Apply EA: X_aligned = R^(-1/2) X for every trial. Returns float32."""
    whitener = _symmetric_power(reference, -0.5, eps)
    aligned = np.einsum("cd,tds->tcs", whitener, np.asarray(X, dtype=np.float64))
    return aligned.astype(np.float32)
