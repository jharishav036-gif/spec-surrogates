"""Split-conformal calibration for ensembles of surrogate trajectories.

Two calibration layers are used in the study:

1. One-step calibration (per dimension): nonconformity score
       s_ij = |y_ij - mu_ij| / (sigma_ij + eps)
   with mu, sigma the ensemble mean and standard deviation of the one-step
   prediction. The prediction interval is mu_j +/- q_j (sigma_j + eps),
   q_j the finite-sample conformal quantile at level 1 - alpha. The
   guarantee P(y_j in interval) >= 1 - alpha holds marginally whenever
   calibration and test pairs are exchangeable.

2. Horizon-wise calibration for rollouts: at each horizon h the same
   normalised score is computed from *independently rolled-out* ensemble
   trajectories on the calibration set; per-horizon, per-dimension
   quantiles give marginal coverage at each horizon. A joint (all
   dimensions simultaneously) quantile uses max_j scores.

The ensemble spread enters only as a normalisation (adaptive width);
the guarantee is distribution-free and does not require the spread to be
a calibrated variance.
"""

from __future__ import annotations

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile at level 1 - alpha."""
    n = len(scores)
    if n == 0:
        return np.inf
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def calibrate_one_step(ens_pred_mean, ens_pred_std, Y, alpha=0.10, eps=1e-3):
    """Per-dimension conformal quantiles for one-step predictions.

    ens_pred_mean, ens_pred_std: (n, d); Y: (n, d). Returns q (d,).
    """
    scores = np.abs(Y - ens_pred_mean) / (ens_pred_std + eps)
    d = Y.shape[1]
    q = np.empty(d)
    for j in range(d):
        q[j] = conformal_quantile(scores[:, j], alpha)
    return q


def one_step_interval(ens_pred_mean, ens_pred_std, q, eps=1e-3):
    """Returns low, high arrays of shape (n, d)."""
    half = q[None, :] * (ens_pred_std + eps)
    return ens_pred_mean - half, ens_pred_mean + half


def horizon_scores(member_rollouts, Y, eps=1e-3):
    """Normalised nonconformity scores for trajectory rollouts.

    member_rollouts: (M, T, n_traj, d) predictions (each member rolled out
    independently from the true initial condition).
    Y: (T, n_traj, d) ground truth.
    Returns scores (T, n_traj, d), ensemble mean (T, n_traj, d),
    ensemble std (T, n_traj, d).
    """
    mu = member_rollouts.mean(axis=0)
    sd = member_rollouts.std(axis=0)
    scores = np.abs(Y - mu) / (sd + eps)
    return scores, mu, sd


def calibrate_horizons(member_rollouts, Y, alpha=0.10, joint: bool = False):
    """Per-horizon conformal quantiles from calibration rollouts.

    Returns q of shape (T, d) (joint=False) or (T,) (joint=True).
    """
    scores, _, _ = horizon_scores(member_rollouts, Y)
    T, n_traj, d = scores.shape
    if joint:
        scores = scores.max(axis=2)  # (T, n_traj)
        q = np.array([conformal_quantile(scores[t], alpha) for t in range(T)])
    else:
        q = np.empty((T, d))
        for t in range(T):
            for j in range(d):
                q[t, j] = conformal_quantile(scores[t, :, j], alpha)
    return q


def horizon_intervals(member_rollouts, q, eps=1e-3):
    """Prediction intervals for test rollouts from member predictions.

    Returns low, high, mu, sd with shapes (T, n_traj, d) (q: (T, d))
    or (T, n_traj) for the joint case (q: (T,)).
    If the calibration rollouts are shorter than the test rollouts, the
    last calibrated quantile is extended to the remaining horizons
    (conservative under monotone error growth).
    """
    T = member_rollouts.shape[1]
    if q.shape[0] < T:
        pad = np.repeat(q[-1:], T - q.shape[0], axis=0)
        q = np.concatenate([q, pad], axis=0)
    mu = member_rollouts.mean(axis=0)
    sd = member_rollouts.std(axis=0)
    if q.ndim == 2:          # per-dimension quantiles (T, d)
        half = q[:, None, :] * (sd + eps)
    else:                    # joint quantiles (T,)
        half = q[:, None, None] * (sd + eps)
    return mu - half, mu + half, mu, sd


def empirical_coverage(low, high, Y):
    """Fraction of truth inside [low, high] (mean over traj and dims)."""
    return float(np.mean((Y >= low) & (Y <= high)))


def interval_width(low, high):
    return float(np.mean(high - low))


def crps_ensemble(members, y):
    """Empirical CRPS for an ensemble forecast.

    members: (M, ...) forecasts; y: (...) truth, broadcastable.
    CRPS = (1/M) sum |m - y| - (1 / (2 M^2)) sum sum |m - m'|.
    """
    M = members.shape[0]
    m_y = np.abs(members - y[None, ...]).mean(axis=0)
    flat = members.reshape(M, -1)
    pair = np.abs(flat[:, None, :] - flat[None, :, :]).sum(axis=(0, 1))
    pair = pair.reshape(members.shape[1:]) / (2.0 * M * M)
    return m_y - pair


def rolling_coverage_alarm(low, high, Y, window=40, alpha=0.01,
                           nominal=0.90):
    """First horizon at which rolling empirical coverage drops below the
    binomial lower confidence bound (shift detection time)."""
    inside = np.all((Y >= low) & (Y <= high), axis=-1)  # (T, n_traj)
    T = inside.shape[0]
    if T < window:
        return np.nan
    from scipy.stats import binomtest
    for t in range(window, T + 1):
        emp = inside[t - window:t].mean()
        p = binomtest(int(round(emp * window)), window, nominal).pvalue
        if p < alpha and emp < nominal:
            return float(t)
    return np.nan
