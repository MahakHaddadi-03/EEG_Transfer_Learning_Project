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
