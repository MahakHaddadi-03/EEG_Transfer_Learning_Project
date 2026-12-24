def csp_filters(cov0: np.ndarray, cov1: np.ndarray, n_components: int = N_COMPONENTS) -> np.ndarray:
    """Binary CSP filters (n_components, C); same selection rule as MNE."""
    values, vectors = linalg.eigh(cov0, cov0 + cov1)
    order = np.argsort(np.abs(values - 0.5))[::-1]
    return vectors[:, order].T[:n_components]
