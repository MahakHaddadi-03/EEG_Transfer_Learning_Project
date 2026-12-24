    for h in subjects:
        if h in done:
            continue
        new = []
        new_beh = []
        others = [j for j in subjects if j != h]
        if max_train is not None and max_train < len(others):
            picked = np.random.default_rng(seed * 1000 + h).choice(others, size=max_train, replace=False)
            others = sorted(int(j) for j in picked)
        for j in [h] + others:
            src = [sources[s] for s in subjects if s not in (h, j)]
            tgt = targets[j]
            n_test = len(tgt.cov_test)
            if behavior_csv is not None:
                # one fit gives predictions for the test trials AND the unlabeled adaptation trials
                tgt = cu.Target(tgt.name, tgt.cov_adapt, np.concatenate([tgt.cov_test, tgt.cov_adapt]))
            adapt_preds = {}
            for strat in families:
                y_pred, _ = cu.PREDICTORS[strat](src, tgt)
                ba = float(balanced_accuracy_score(y_tests[j], y_pred[:n_test]))
                new.append({"held_out": h, "subject": j, "strategy": strat, "ba": ba})
                adapt_preds[strat] = np.asarray(y_pred[n_test:])
            if behavior_csv is not None:
                new_beh.append({"held_out": h, "subject": j, **behavior_features(adapt_preds)})
