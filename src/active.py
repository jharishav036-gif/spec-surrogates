"""Active learning: pool-based acquisition with retraining from scratch.

Acquisition strategies
----------------------
random       uniform sampling from the unlabelled pool (baseline).
uncertainty  ensemble-spread acquisition: candidates scored by the maximum
             normalised ensemble standard deviation at the candidate state.
diversity    max-min (farthest-point) selection against the already
             labelled set, on a random candidate sub-batch.

Each round retrains a fresh ensemble (no warm starts) on the current
labelled set; the test metric is the mean VPT over the fixed test set.
The "label budget" counts sampled states whose successor frame is the
label - exactly the quantity that is expensive in real simulations.
"""

from __future__ import annotations

import numpy as np

from .training import TRAIN_CFG, get_pairs, train_ensemble


def _candidate_batch(pool_size, selected, rng, n_cand=1024):
    unselected = np.setdiff1d(np.arange(pool_size), selected,
                              assume_unique=False)
    if len(unselected) <= n_cand:
        return unselected
    return rng.choice(unselected, size=n_cand, replace=False)


def _acquire(system, ens, pool_X, selected, rng, strategy, batch):
    cand = _candidate_batch(len(pool_X), selected, rng)
    if strategy == "random":
        return rng.choice(cand, size=min(batch, len(cand)), replace=False)
    if strategy == "uncertainty":
        _, sd = ens.predict(pool_X[cand])
        score = sd.max(axis=1) if sd.ndim > 1 else np.abs(sd)
        order = np.argsort(score)[::-1]
        return cand[order[:batch]]
    if strategy == "diversity":
        Xc = pool_X[cand]
        mu = np.asarray(ens.nets[0].mu.numpy(), dtype=np.float64)
        sdv = np.asarray(ens.nets[0].sigma.numpy(), dtype=np.float64)
        Zc = (Xc - mu) / sdv
        Zsel = (pool_X[np.array(sorted(selected))] - mu) / sdv \
            if len(selected) else np.zeros((1, Zc.shape[1]))
        d2 = np.min(((Zc[:, None, :] - Zsel[None, :, :]) ** 2).sum(-1), axis=1)
        order = np.argsort(d2)[::-1]
        return cand[order[:batch]]
    raise ValueError(strategy)


def al_loop(system, data, strategy, seed, n0, n_rounds, round_size,
            M=3, epochs=None, test_x0=None, test_truth=None, meta=None,
            eval_fn=None, pool_X=None, pool_Y=None, val_X=None, val_Y=None):
    """Run one active-learning trajectory; returns list of round records.

    Early stopping uses a fixed external validation split (the pool tail,
    the same split E3 uses) passed in as val_X/val_Y: it is disjoint from
    the labelled pool, identical across strategies and rounds, and is
    model-selection data rather than labelled training data.  If val_X is
    not given, the last 64 labelled pairs are used (legacy behaviour).
    """
    meta = meta or data["meta"]
    if pool_X is None or pool_Y is None:
        X_all, Y_all, _, _ = get_pairs(system, data, seed)
        pool_X, pool_Y = X_all, Y_all
    cfg = dict(TRAIN_CFG[system])
    if epochs is not None:
        cfg["epochs"] = epochs
    rng = np.random.default_rng(7000 + seed * 10)
    selected = np.sort(rng.choice(len(pool_X), size=n0, replace=False))
    records = []
    for r in range(n_rounds + 1):
        if val_X is not None:
            Xv, Yv = val_X, val_Y
        else:
            Xv, Yv = pool_X[selected][-64:], pool_Y[selected][-64:]
        ens, _ = train_ensemble(system, "spec", pool_X[selected],
                                pool_Y[selected], Xv, Yv, meta, seed, M=M,
                                cfg=cfg)
        rec = eval_fn(ens) if eval_fn is not None else {}
        rec.update(system=system, strategy=strategy, seed=seed,
                   round=r, n_labels=int(len(selected)))
        records.append(rec)
        if r == n_rounds:
            break
        new_idx = _acquire(system, ens, pool_X, selected, rng, strategy,
                           round_size)
        selected = np.sort(np.concatenate([selected, new_idx]))
    return records
