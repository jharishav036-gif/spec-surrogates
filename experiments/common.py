"""Shared experiment machinery: baseline rollouts, unified evaluation,
and CSV/npz bookkeeping.

Every method is evaluated through the same pipeline: an array of
independently rolled-out member predictions of shape (M, T, n_traj, d)
(the "ensemble axis"), from which fidelity metrics (NMSE curve, VPT) and,
when a calibration set is provided, horizon-conformal uncertainty metrics
(coverage, width, CRPS) are computed. Deterministic baselines enter with
M = 1; echo-state networks with M = 3 reservoir seeds.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from src import systems as S
from src import conformal as CF
from src import metrics as MT
from src.baselines import DMDModel, EchoStateNetwork, PersistenceModel
from src.training import get_pairs, train_ensemble

RESULTS = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "results")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(os.path.join(RESULTS, "rollout_examples"), exist_ok=True)

# Evaluation protocol per system: rollouts start at frame `warm` of each
# test/calibration trajectory. The echo-state-network baselines use the
# frames [0, warm) of the SAME trajectory to synchronise their reservoir
# state (the standard continuation protocol for reservoir computing);
# state-based models receive only the state at frame `warm` - no other
# method sees any part of the evaluated trajectory.
EVAL = {
    "lorenz": dict(T=800, warm=200, nmse_t=[1.0, 2.0, 5.0, 10.0], dt=0.1,
                   vpt_thresh=1.0),
    "robertson": dict(T=160, warm=0, nmse_t=[20.0, 60.0, 120.0], dt=1.0,
                      vpt_thresh=1.0),
    "ks": dict(T=160, warm=80, nmse_t=[5.0, 10.0, 20.0], dt=0.25,
               vpt_thresh=1.0),
    "pendulum": dict(T=600, warm=0, nmse_t=[5.0, 10.0, 30.0], dt=0.1,
                     vpt_thresh=1.0),
}


def test_calib_arrays(system, data):
    """Evaluation arrays under the continuation protocol.

    x0 = state at frame ``w`` (the last observed frame; for w = 0 it is
    the first recorded frame of each test trajectory).  The truth for
    comparison starts one frame later: rollouts emit ``out[t]`` = the
    predicted state at frame ``w + 1 + t`` (every rollout in this repo
    applies its map once to x0 before the first output frame), so
    ``truth[t] = test[w + 1 + t]`` is the aligned target.  ``warm`` is
    the prefix *before* x0 (ESN reservoir history; the ESN rollout
    itself consumes x0 as its first input, so x0 is not duplicated).
    """
    test = data["test"]["traj"]           # (T_total, n, d)
    calib = data["calib"]["traj"]
    ev = EVAL[system]
    w = ev["warm"]
    test = test[:w + 1 + ev["T"]].astype(np.float64)
    calib = calib[:w + 1 + ev["T"]].astype(np.float64)
    x0_test = test[w].copy()              # (n, d)
    x0_calib = calib[w].copy()
    warm_test = test[:w].copy() if w else None
    warm_calib = calib[:w].copy() if w else None
    return test[w + 1:], calib[w + 1:], x0_test, x0_calib, warm_test, warm_calib


def train_var(system, data):
    return np.asarray(data["meta"]["train_var"], dtype=float)


# --------------------------------------------------------------------------- #
# Baseline rollouts: each returns (M, T, n, d)
# --------------------------------------------------------------------------- #


def persistence_rollout(system, data, x0):
    T = EVAL[system]["T"]
    return PersistenceModel().rollout(x0, T)[None]  # (1,T,n,d)


def dmd_rollout(system, data, X, Y, x0):
    T = EVAL[system]["T"]
    meta = data["meta"]
    m = DMDModel().fit(X, Y, meta["mu"], meta["sigma"])
    return m.rollout(x0, T)[None]


def esn_rollouts(system, data, x0, seeds, hparams=None, warm_seqs=None):
    """Fit ESNs (teacher-forced on the training sequences) and roll them
    out autonomously. warm_seqs: (warm, n, d) prefix frames of the very
    trajectories being rolled out (continuation protocol); for systems
    with warm=0 the reservoir is initialised from the training-pool tail
    instead. Returns (M, T, n, d)."""
    T = EVAL[system]["T"]
    meta = data["meta"]
    pool = data["pool"]["states"] if system in ("lorenz", "ks") \
        else data["pool"]["traj"]
    if system in ("lorenz", "ks"):
        n_val = meta["n_val"]
        train_seq = pool[:len(pool) - n_val]          # (T, d)
        train_seq = train_seq[:, None, :]             # (T, 1, d)
    else:
        train_seq = pool                              # (T, n, d)
    outs = []
    for s in seeds:
        hp = dict(hparams or {})
        hp["seed"] = s
        m = EchoStateNetwork(**hp).fit_sequences(train_seq, meta["mu"],
                                                 meta["sigma"])
        if warm_seqs is not None and len(warm_seqs):
            Zw = (np.asarray(warm_seqs, dtype=float) - meta["mu"]) \
                / meta["sigma"]
            _, h0 = m._run_states(Zw, np.zeros((Zw.shape[1],
                                                m.p["n_reservoir"])))
        else:
            # No observed history: settle the reservoir on each forecast
            # origin with a constant-input washout (standard ESN practice
            # for initial-condition-only forecasts; no test information
            # beyond x0 itself is used).
            Z0 = (np.asarray(x0, dtype=float) - meta["mu"]) / meta["sigma"]
            Zw = np.repeat(Z0[None, :, :], 100, axis=0)   # (100, n, d)
            _, h0 = m._run_states(Zw, np.zeros((Zw.shape[1],
                                                m.p["n_reservoir"])))
        outs.append(m.rollout(x0, T, h0=h0))
    return np.stack(outs, axis=0)  # (M,T,n,d)


def rk4_stride_rollout(system, data, x0):
    """Classical explicit integrator advanced with ONE step of size equal
    to the surrogate stride (uses the true right-hand side)."""
    T = EVAL[system]["T"]
    if system == "lorenz":
        meta = data["meta"]
        rhs = lambda x: S.lorenz_rhs(x, meta["sys_sigma"], meta["sys_rho"],
                                     meta["sys_beta"])
        dt = meta["dt"]
    elif system == "pendulum":
        rhs = S.pendulum_sc_rhs
        dt = data["meta"]["dt"]
    else:
        raise ValueError(system)
    x = np.asarray(x0, dtype=float).copy()
    out = np.empty((T,) + x.shape)
    for t in range(T):
        x = S.rk4_step(rhs, x, dt)
        out[t] = x
    return out[None]


def verlet_stride_rollout(data, x0):
    """Stormer-Verlet advanced with one step per frame, the symplectic
    classical baseline. Operates on (q, p) recovered from the (s, c, p)
    states, then maps back for comparison."""
    T = EVAL["pendulum"]["T"]
    dt = data["meta"]["dt"]
    x = np.asarray(x0, dtype=float).copy()
    qp = S.sc_to_qp(x)
    out = np.empty((T,) + x.shape)
    for t in range(T):
        qp = S.verlet_step(qp, dt)
        out[t] = S.qp_to_sc(qp)
    return out[None]


def robertson_rk4_stride_rollout(data, x0):
    """Explicit RK4 stepped through physical time between log-grid
    frames (the naive approach that stiffness punishes)."""
    meta = data["meta"]
    t_grid = np.asarray(meta["t_grid"])
    T = EVAL["robertson"]["T"]
    x = np.asarray(x0, dtype=float).copy()
    out = np.empty((T,) + x.shape)
    for t in range(T):
        h = (t_grid[t + 1] - t_grid[t])
        x = S.rk4_step(lambda z: S.robertson_rhs(z, meta["k"][0], meta["k"][1],
                                                  meta["k"][2]), x, h)
        out[t] = x
    return out[None]


def ks_integrator_stride_rollout(data, x0, scheme="ifrk4"):
    """KS reference scheme applied with ONE internal step per frame
    (stride = frame stride, no substeps) - the classical-integrator-at-
    surrogate-stride baseline for the PDE."""
    meta = data["meta"]
    L, N = meta["L"], meta["N"]
    T = EVAL["ks"]["T"]
    if scheme == "ifrk4":
        sim = S.KSReference(L, N, dt=meta["frame_dt"])
        x = np.asarray(x0, dtype=float).copy()
        out = np.empty((T,) + x.shape)
        for t in range(T):
            x = sim.step(x)
            out[t] = x
        return out[None]
    # explicit RK4 with spectral rhs
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=L / N)
    lin = k ** 2 - k ** 4

    def rhs(u):
        uh = np.fft.fft(u)
        nl = -(0.5j) * k * np.fft.fft(np.fft.ifft(uh) ** 2)
        return np.real(np.fft.ifft(lin * uh + nl))

    dt = meta["frame_dt"]
    x = np.asarray(x0, dtype=float).copy()
    out = np.empty((T,) + x.shape)
    for t in range(T):
        x = S.rk4_step(rhs, x, dt)
        out[t] = x
    return out[None]


# --------------------------------------------------------------------------- #
# Unified evaluation
# --------------------------------------------------------------------------- #


def evaluate_members(system, members, truth, calib_members, calib_truth,
                     data, alpha=0.10):
    """members: (M,T,n,d) test rollouts; truth: (T,n,d) aligned so that
    truth[t] is the state one stride after the last observed frame plus t
    strides.  calib_members: (M,Tc,nc,d) or None.

    The returned NMSE/coverage curves are indexed by horizon in units of
    dt: index 0 is the observation itself (exact zero error, exact
    containment, zero spread), index i is i * dt ahead of x0.
    """
    meta = data["meta"]
    tv = train_var(system, data)
    ev = EVAL[system]
    mu = members.mean(axis=0)
    curve = MT.nmse_curve(mu, truth, tv)
    curve = np.concatenate([[0.0], curve])   # horizon-0 point is exact
    res = dict(
        vpt=MT.vpt_from_curve(curve, ev["dt"], ev["vpt_thresh"]),
        vpt_half=MT.vpt_from_curve(curve, ev["dt"], 0.5),
    )
    for t in ev["nmse_t"]:
        res[f"nmse@{t}"] = MT.nmse_at(curve, ev["dt"], t)
    res["nmse_rollout"] = float(curve.mean())
    finite = np.isfinite(curve)
    res["diverged"] = bool((~finite).any() or (curve > 1e6).any())
    if calib_members is not None:
        q = CF.calibrate_horizons(calib_members, calib_truth, alpha=alpha)
        low, high, _, _ = CF.horizon_intervals(members, q)
        res["coverage"] = CF.empirical_coverage(low, high, truth)
        inside = np.all((truth >= low) & (truth <= high), axis=-1)
        res["coverage_joint"] = float(inside.mean())
        res["width"] = CF.interval_width(low, high)
        try:
            res["crps"] = float(CF.crps_ensemble(members, truth).mean())
        except Exception:
            res["crps"] = np.nan
    return res, curve


def eval_network_method(system, method, data, seed, alpha=0.10,
                        n_members=None, eval_curves=True):
    """Train one ensemble for a seed and evaluate it fully."""
    X, Y, Xv, Yv = get_pairs(system, data, seed)
    t0 = time.time()
    ens, hist = train_ensemble(system, method, X, Y, Xv, Yv, data["meta"],
                               seed, M=n_members)
    train_time = time.time() - t0
    test, calib, x0_test, x0_calib, _wtest, _wcal = \
        test_calib_arrays(system, data)
    members = ens.rollout(x0_test, EVAL[system]["T"])       # (M,T,n,d)
    calib_members = ens.rollout(x0_calib, EVAL[system]["T"])  # (M,Tc,nc,d)
    res, curve = evaluate_members(system, members, test, calib_members,
                                  calib, data, alpha)
    res["train_time_s"] = train_time
    res["n_params"] = int(hist[0]["params"]) if hist else 0
    res["method"] = method
    res["seed"] = seed
    # structural metrics
    if system == "lorenz":
        from src.data import LORENZ
        res["sym_err"] = MT.symmetry_error(lambda z: ens.predict(z)[0],
                                           X[:512], LORENZ["group"])
    if system == "pendulum":
        from src.data import PENDULUM
        res["sym_err"] = MT.symmetry_error(lambda z: ens.predict(z)[0],
                                           X[:512], PENDULUM["group"])
        res["energy_drift"] = MT.energy_drift(members.mean(0),
                                              S.pendulum_hamiltonian_sc)
    if system == "ks":
        from src.data import KS
        res["sym_err"] = MT.symmetry_error(lambda z: ens.predict(z)[0],
                                           X[:256], KS["group"])
    if system == "robertson":
        res["cons_err"] = MT.conservation_error(members.mean(0))
    if eval_curves:
        # per-horizon coverage for the calibration-reliable range
        q = CF.calibrate_horizons(calib_members, calib, alpha=alpha)
        low, high, _, _ = CF.horizon_intervals(members, q)
        cov = ((test >= low) & (test <= high)).mean(axis=(1, 2))  # (T,)
        sd = members.std(axis=0)
        res["_curves"] = dict(nmse=curve, coverage=np.concatenate(
            [[1.0], cov]), spread=np.concatenate(
            [[0.0], sd.mean(axis=(1, 2))]),
            members=members, truth=test)
    return res, ens, members


def append_csv(path, rows, fieldnames=None):
    if not rows:
        return
    if fieldnames is None:
        fieldnames = [k for k in rows[0] if not k.startswith("_")]
    import csv
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
