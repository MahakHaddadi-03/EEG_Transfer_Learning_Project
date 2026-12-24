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
