"""Experiment 6: inference cost - surrogate vs classical integration.

Wall-clock cost of advancing one trajectory by one surrogate stride
(one network forward pass per frame vs the classical integrator's
per-frame work at the same stride and accuracy convention):

* Lorenz:  SPEC forward pass  vs  RK4 with the reference sub-stepping
           (50 substeps of dt/50 per frame, the cost the reference
           generator pays for a chaotic system at this stride).
* KS:      SPEC forward pass  vs  IF-RK4 (16 internal pseudo-spectral
           substeps per frame - the reference scheme).
* Robertson: SPEC forward pass vs BDF reference (scipy solve_ivp) per
           frame.

All timings are medians over repeats, batched over the test-trajectory
batch (n = 20 / 10 / 10) as in the E1 rollouts.  Reported: microseconds
per trajectory-frame and the classical/surrogate ratio.

Outputs: results/e6_speedup.csv (no seeds - pure timing).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import EVAL, RESULTS, append_csv, test_calib_arrays
from src import systems as S
from src.data import load_system
from src.training import TRAIN_CFG, get_pairs, train_ensemble

E6_FIELDS = ["system", "method", "us_per_traj_frame", "n_traj",
             "frames_measured", "note"]


def bench(fn, repeats=5, warmup=1):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def run_lorenz(data):
    test, _cal, x0, _x0c, _wt, _wc = test_calib_arrays("lorenz", data)
    meta = data["meta"]
    X, Y, Xv, Yv = get_pairs("lorenz", data, 1)
    ens, _ = train_ensemble("lorenz", "spec", X, Y, Xv, Yv, meta, 1,
                            M=TRAIN_CFG["lorenz"]["M"])
    n = len(x0)
    F = 50                      # frames per timing repeat
    t_net = bench(lambda: ens.rollout(x0, F, member=0))
    rhs = lambda z: S.lorenz_rhs(z, meta["sys_sigma"], meta["sys_rho"],
                                 meta["sys_beta"])
    sub = 50                     # reference sub-stepping (data generator)

    def classical():
        S.rk4_trajectory(rhs, x0, F, meta["dt"], substeps=sub)
    t_cl = bench(classical, repeats=3)
    return [("lorenz", "spec", t_net * 1e6 / (n * F), n, F,
             f"1 forward pass/frame, batch {n}"),
            ("lorenz", "rk4_reference", t_cl * 1e6 / (n * F), n, F,
             f"RK4 x{sub} substeps/frame (reference convention)")]


def run_ks(data):
    test, _cal, x0, _x0c, _wt, _wc = test_calib_arrays("ks", data)
    meta = data["meta"]
    X, Y, Xv, Yv = get_pairs("ks", data, 1)
    ens, _ = train_ensemble("ks", "spec", X, Y, Xv, Yv, meta, 1,
                            M=TRAIN_CFG["ks"]["M"])
    n = len(x0)
    F = 20
    t_net = bench(lambda: ens.rollout(x0, F, member=0))
    sim = S.KSReference(meta["L"], meta["N"], meta["dt_int"])
    stride = meta["stride"]

    def classical():
        # the reference scheme integrates one field at a time (this is
        # how the datasets themselves were generated); each call advances
        # F frames at `stride` internal substeps per frame
        for i in range(n):
            u = sim.run(x0[i], F, stride=stride)[-1]
    t_cl = bench(classical, repeats=3)
    return [("ks", "spec", t_net * 1e6 / (n * F), n, F,
             f"1 conv forward pass/frame, batch {n}"),
            ("ks", "ifrk4_reference", t_cl * 1e6 / (n * F), n, F,
             f"IF-RK4 x{stride} substeps/frame (reference scheme)")]


def run_robertson(data):
    test, _cal, x0, _x0c, _wt, _wc = test_calib_arrays("robertson", data)
    meta = data["meta"]
    X, Y, Xv, Yv = get_pairs("robertson", data, 1)
    ens, _ = train_ensemble("robertson", "spec", X, Y, Xv, Yv, meta, 1,
                            M=TRAIN_CFG["robertson"]["M"])
    n = len(x0)
    t_grid = np.asarray(meta["t_grid"])
    F = 40
    t_net = bench(lambda: ens.rollout(x0, F, member=0))
    k = meta["k"]

    def classical():
        for i in range(n):
            S.robertson_reference(x0[i], t_grid[:F + 1], k1=k[0])
    t_cl = bench(classical, repeats=3)
    return [("robertson", "spec", t_net * 1e6 / (n * F), n, F,
             f"1 forward pass/frame, batch {n}"),
            ("robertson", "bdf_reference", t_cl * 1e6 / (n * F), n, F,
             "scipy BDF over the log grid (reference scheme)")]


def main():
    rows = []
    for system, runner in [("lorenz", run_lorenz), ("ks", run_ks),
                           ("robertson", run_robertson)]:
        data = load_system(system)
        rows += runner(data)
        for r in rows[-2:]:
            print(f"{r[0]:10s} {r[1]:16s} {r[2]:10.2f} us/traj-frame")
    dict_rows = [dict(system=r[0], method=r[1],
                      us_per_traj_frame=r[2], n_traj=r[3],
                      frames_measured=r[4], note=r[5]) for r in rows]
    append_csv(os.path.join(RESULTS, "e6_speedup.csv"), dict_rows,
               fieldnames=E6_FIELDS)


if __name__ == "__main__":
    main()
