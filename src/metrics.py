"""Evaluation metrics: rollout error, valid prediction time, coverage,
sharpness, CRPS, structural (symmetry / conservation / energy) errors.

Conventions
-----------
* Normalised MSE uses the per-dimension variance of the *training pool*
  (never test statistics), so the no-skill level NMSE = 1 corresponds to
  predicting the training mean.
* Valid prediction time (VPT) is the first time at which the NMSE curve
  crosses 1.0 (error equal to attractor variance), linearly interpolated
  between frames. It is reported in physical time units.
"""

from __future__ import annotations

import numpy as np


def nmse_curve(pred, truth, train_var):
    """pred, truth: (T, n_traj, d); train_var: (d,). Returns (T,)."""
    err = (pred - truth) ** 2
    num = err.sum(axis=-1).mean(axis=-1)        # (T,) mean over trajectories
    denom = float(np.sum(train_var))
    return num / denom


def vpt_from_curve(curve, dt, threshold=1.0):
    """First crossing time of the NMSE curve, linearly interpolated."""
    T = len(curve)
    above = np.where(curve >= threshold)[0]
    if len(above) == 0:
        return float(T * dt)
    i = above[0]
    if i == 0:
        return 0.0
    c0, c1 = curve[i - 1], curve[i]
    frac = (threshold - c0) / (c1 - c0) if c1 != c0 else 0.0
    return float((i - 1 + frac) * dt)


def nmse_at(curve, dt, t):
    """NMSE interpolated at physical time t (last value beyond the end)."""
    idx = t / dt
    i = int(np.floor(idx))
    if i >= len(curve) - 1:
        return float(curve[-1])
    frac = idx - i
    return float(curve[i] * (1 - frac) + curve[i + 1] * frac)


def symmetry_error(predict_fn, X, group, n_samples=None):
    """Relative residual ||F(g x) - g F(x)|| / (||F(x)|| + eps).

    Exact for equivariant architectures (machine precision); measures how
    much a plain network violates the symmetry. X: (n, d) physical states.
    """
    if group is None:
        return 0.0
    if n_samples is not None and len(X) > n_samples:
        X = X[:n_samples]
    Fx = predict_fn(X)
    gX = group.apply(X, 1)
    FgX = predict_fn(gX)
    gFx = group.apply(Fx, 1)
    num = np.linalg.norm(FgX - gFx, axis=-1)
    den = np.linalg.norm(Fx, axis=-1) + 1e-12
    return float(np.median(num / den))


def conservation_error(traj):
    """Max |sum_j x_j - sum_j x_0j| over a trajectory (T, ..., d)."""
    s = traj.sum(axis=-1)
    return float(np.max(np.abs(s - s[0])))


def energy_drift(traj, hamiltonian):
    """Max |H(t) - H(0)| over a trajectory (T, n, 2)."""
    H = hamiltonian(traj)
    return float(np.max(np.abs(H - H[0])))


def bootstrap_ci(values, stat=np.mean, n_boot=10_000, alpha=0.05, rng=None):
    """Percentile bootstrap CI for a statistic of an array of values."""
    rng = rng or np.random.default_rng(7)
    values = np.asarray(values)
    stats = np.empty(n_boot)
    n = len(values)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[b] = stat(values[idx])
    return float(stat(values)), float(np.quantile(stats, alpha / 2)), \
        float(np.quantile(stats, 1 - alpha / 2))


def paired_vpt_table(rows):
    """rows: list of dicts with keys seed, method, vpt. Returns a dict
    method -> array of VPT over seeds (aligned by seed)."""
    by_method = {}
    for r in rows:
        by_method.setdefault(r["method"], {})[r["seed"]] = r["vpt"]
    seeds = sorted({r["seed"] for r in rows})
    return {m: np.array([d[s] for s in seeds if s in d])
            for m, d in by_method.items()}
