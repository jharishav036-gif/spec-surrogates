"""Hyper-parameter selection on VALIDATION data only (never test).

Selects:
  * physics weight lambda for the vector-field prior (Lorenz) and the
    energy prior (pendulum), over a pre-registered grid;
  * MLP hidden width on Lorenz;
  * ESN hyper-parameters per system over a documented grid, scored by
    validation rollout NMSE.

Results go to results/hparam_selection.csv and results/hparams_selected.json
and are consumed by exp1..exp5.
"""

from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import (EVAL, RESULTS, append_csv, save_json,
                                test_calib_arrays, train_var)
from src import metrics as MT
from src import systems as S
from src.baselines import EchoStateNetwork
from src.data import load_system
from src.models import single_net_rollout
from src.training import TRAIN_CFG, get_pairs, make_net, train_member


def val_rollout_set(system, data, n_starts=8, T=200):
    """Rollout starts and truth entirely inside the validation region,
    with continuation warm-up prefixes where the protocol requires them."""
    meta = data["meta"]
    if system in ("lorenz", "ks"):
        pool = data["pool"]["states"]
        n_val = meta["n_val"]
        cut = len(pool) - n_val
        warm = 80
        idx = np.linspace(cut + warm + 10, len(pool) - T - 2,
                          n_starts).astype(int)
        starts = pool[idx]
        truth = np.stack([pool[i + 1:i + 1 + T] for i in idx], axis=1)
        warm_seqs = np.stack([pool[i - warm:i] for i in idx], axis=1)
        return starts, truth, T, warm_seqs
    val = data["val"]["traj"]
    T = min(T, val.shape[0] - 1)
    starts = val[0]
    truth = val[1:T + 1]
    return starts, truth, T, None


def tune_lambda_and_width(system, data):
    rows = []
    X, Y, Xv, Yv = get_pairs(system, data, seed=0)
    starts, truth, T, _warm = val_rollout_set(system, data)
    tv = train_var(system, data)
    grid_lam = [0.0, 0.05, 0.2, 1.0] if system == "lorenz" else \
        [0.0, 0.1, 0.5, 2.0]
    for lam in grid_lam:
        for width in [64, 128]:
            vals = []
            for seed in (0, 1):
                cfg = dict(TRAIN_CFG[system])
                cfg["core_kwargs"] = dict(cfg["core_kwargs"], hidden=width)
                net, h = train_member(system, "spec", X, Y, Xv, Yv,
                                      data["meta"], seed, 0, cfg=cfg,
                                      lam_override=lam)
                pred = single_net_rollout(net, starts, T)
                curve = MT.nmse_curve(pred, truth, tv)
                vals.append(MT.nmse_at(curve, EVAL[system]["dt"],
                                       EVAL[system]["nmse_t"][1]))
            rows.append(dict(system=system, kind="lambda_width", lam=lam,
                             width=width, val_nmse=float(np.mean(vals))))
            print(rows[-1])
    best = min(rows, key=lambda r: r["val_nmse"])
    return best, rows


def tune_esn(system, data):
    meta = data["meta"]
    starts, truth, T, warm_seqs = val_rollout_set(system, data)
    tv = train_var(system, data)
    pool = data["pool"]["states"] if system in ("lorenz", "ks") \
        else data["pool"]["traj"]
    if system in ("lorenz", "ks"):
        train_seq = pool[:len(pool) - meta["n_val"]][:, None, :]
    else:
        train_seq = pool
    grids = {
        "lorenz": dict(n_reservoir=[300, 800], spectral_radius=[0.6, 0.9, 0.99],
                       leak=[0.3, 1.0], ridge=[1e-8, 1e-6, 1e-4]),
        "robertson": dict(n_reservoir=[300, 800], spectral_radius=[0.9, 0.99],
                          leak=[0.3, 1.0], ridge=[1e-8, 1e-5]),
        "ks": dict(n_reservoir=[800, 1600], spectral_radius=[0.9, 0.99],
                   leak=[0.3, 1.0], ridge=[1e-8, 1e-5]),
        "pendulum": dict(n_reservoir=[300, 800], spectral_radius=[0.9, 0.99],
                         leak=[0.3, 1.0], ridge=[1e-8, 1e-5]),
    }[system]
    keys = list(grids)
    rows = []
    for combo in itertools.product(*[grids[k] for k in keys]):
        hp = dict(zip(keys, combo))
        hp["seed"] = 0
        try:
            m = EchoStateNetwork(**hp).fit_sequences(train_seq, meta["mu"],
                                                     meta["sigma"])
            if warm_seqs is not None:
                Zw = (warm_seqs - meta["mu"]) / meta["sigma"]
                _, h0 = m._run_states(Zw, np.zeros((Zw.shape[1],
                                                    hp["n_reservoir"])))
            else:
                # constant-input washout on the forecast origins (same
                # protocol as the E1 evaluation)
                Z0 = (np.asarray(starts, dtype=float) - meta["mu"]) \
                    / meta["sigma"]
                Zw = np.repeat(Z0[None, :, :], 100, axis=0)
                _, h0 = m._run_states(Zw, np.zeros((Zw.shape[1],
                                                    hp["n_reservoir"])))
            pred = m.rollout(starts, T, h0=h0)
            curve = MT.nmse_curve(pred, truth, tv)
            v = MT.nmse_at(curve, EVAL[system]["dt"],
                           EVAL[system]["nmse_t"][1])
        except Exception:
            v = np.inf
        rows.append(dict(system=system, kind="esn", **hp, val_nmse=v))
        print(rows[-1])
    best = min(rows, key=lambda r: r["val_nmse"])
    return best, rows


def tune_euler_control(system, data):
    """Negative control: first-order (Euler) physics target on Lorenz.

    Same protocol as tune_lambda_and_width (validation rollouts, never
    test); the archived result is that the Euler target degrades rollout
    validation error as lambda grows while the RK4 target improves it,
    which is why the RK4 (fourth-order) target is used everywhere else.
    Appended to hparam_selection.csv as kind='euler_target'.
    """
    rows = []
    X, Y, Xv, Yv = get_pairs(system, data, seed=0)
    starts, truth, T, _warm = val_rollout_set(system, data)
    tv = train_var(system, data)
    for lam in [0.0, 0.05, 0.2]:
        cfg = dict(TRAIN_CFG[system])
        cfg["phys"] = "vector_field_euler"
        net, _h = train_member(system, "spec", X, Y, Xv, Yv,
                               data["meta"], 0, 0, cfg=cfg,
                               lam_override=lam)
        pred = single_net_rollout(net, starts, T)
        curve = MT.nmse_curve(pred, truth, tv)
        rows.append(dict(system=system, kind="euler_target", lam=lam,
                         width=128, val_nmse=float(
                             MT.nmse_at(curve, EVAL[system]["dt"],
                                        EVAL[system]["nmse_t"][1]))))
        print(rows[-1])
    return rows


if __name__ == "__main__":
    import csv
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    all_rows = []
    sel_path = os.path.join(RESULTS, "hparams_selected.json")
    selected = {}
    if os.path.exists(sel_path):
        with open(sel_path) as f:
            selected = json.load(f)
    if part in ("all", "nets"):
        which = sys.argv[2] if len(sys.argv) > 2 and part == "nets" else None
        for system in ["lorenz", "pendulum"]:
            if which and system != which:
                continue
            data = load_system(system)
            best, rows = tune_lambda_and_width(system, data)
            all_rows += rows
            selected[system] = best
            if system == "lorenz":
                all_rows += tune_euler_control(system, data)
    if part in ("all", "esn"):
        which = sys.argv[2] if len(sys.argv) > 2 and part == "esn" else None
        for system in ["lorenz", "robertson", "ks", "pendulum"]:
            if which and system != which:
                continue
            data = load_system(system)
            best, rows = tune_esn(system, data)
            all_rows += rows
            selected[f"esn_{system}"] = best
    append_csv(os.path.join(RESULTS, "hparam_selection.csv"), all_rows)
    save_json(sel_path, selected)
    print(json.dumps(selected, indent=2))
