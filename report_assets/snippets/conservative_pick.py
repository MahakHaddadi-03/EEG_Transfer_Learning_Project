def conservative_pick(Xz, Y, xz, ref: int, margins=MARGINS) -> tuple[int, float]:
    """Default to family `ref`; switch to the alternative with the highest predicted gain
    only if that gain exceeds a margin. The margin is chosen by leave-one-out on the
    TRAINING subjects only (ties -> larger margin = more conservative)."""
    G = Y - Y[:, [ref]]
    n, nf = Y.shape
    alts = [i for i in range(nf) if i != ref]
    loo = np.zeros((n, nf))
    for i in range(n):
        keep = np.arange(n) != i
        loo[i] = _ridge_gain_predict(Xz[keep], G[keep], Xz[[i]])

    def pick(pred, m):
        best = max(alts, key=lambda a: pred[a])
        return best if pred[best] > m else ref

    scores = {}
    for m in margins:
        scores[m] = float(np.mean([Y[i, pick(loo[i], m)] for i in range(n)]))
    best_m = max(margins, key=lambda m: (round(scores[m], 12), m))
    return pick(_ridge_gain_predict(Xz, G, xz), best_m), float(best_m)
