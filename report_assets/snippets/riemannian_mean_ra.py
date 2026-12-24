def riemann_mean(
    covs: np.ndarray, tol: float = 1e-9, max_iter: int = 100, shrink: float = 0.0
) -> np.ndarray:
    """Affine-invariant (Karcher) mean of SPD matrices by fixed-point iteration.

    shrink: every matrix is first moved toward a scaled identity,
    (1-shrink) C + shrink tr(C)/n I. Needed for real EEG because a single-trial
    covariance can have eigenvalues at rounding level, where log is undefined.
    The same constant is used for every subject (it is not tuned).
    """
    covs = np.asarray(covs, dtype=np.float64)
    if shrink:
        n = covs.shape[-1]
        scale = np.trace(covs, axis1=-2, axis2=-1)[:, None, None] / n
        covs = (1.0 - shrink) * covs + shrink * scale * np.eye(n)
    mean = covs.mean(axis=0)
    for _ in range(max_iter):
        root = _sym_apply(mean, np.sqrt)
        inv_root = _sym_apply(mean, lambda v: 1.0 / np.sqrt(v))
        tangent = _sym_apply(np.matmul(np.matmul(inv_root, covs), inv_root), np.log).mean(axis=0)
        mean = np.matmul(np.matmul(root, _sym_apply(tangent, np.exp)), root)
        if np.linalg.norm(tangent) < tol * max(1.0, np.linalg.norm(mean)):
            break
    return (mean + mean.T) / 2.0
