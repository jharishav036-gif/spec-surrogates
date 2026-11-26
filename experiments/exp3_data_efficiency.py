"""Experiment 3: data efficiency - performance vs training-pair budget N.

Nested subsets of the training pool (a fixed permutation per seed) are
used to train each method; evaluation is the fixed E1 test protocol.
The ESN uses the first N frames of the training sequence (its labels are
the successor frames, so the label budget matches).

Outputs: results/e3_data_efficiency.csv
Rows: (system, method, N, seed, vpt, nmse@2.0, nmse@5.0, coverage,
crps, train_time_s).  Idempotent on (system, method, N, seed).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (EVAL, RESULTS, append_csv, esn_rollouts,
                                evaluate_members, test_calib_arrays,
                                train_var)
from experiments.exp1_fidelity_calibration import load_hparams, \
    apply_selected_hparams
from src import metrics as MT
from src.data import load_system
from src.training import TRAIN_CFG, get_pairs, train_ensemble

PLAN = {
    "lorenz": dict(methods=["spec", "mlp", "aug", "esn"],
                   sizes=[64, 256, 1024, 8192], seeds=[1, 2, 3]),
}

E3_FIELDS = ["system", "method", "N", "seed", "vpt", "nmse@2.0",
             "nmse@5.0", "coverage", "crps", "train_time_s"]


def done_keys():
    import csv
    path = os.path.join(RESULTS, "e3_data_efficiency.csv")
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                keys.add((row["system"], row["method"], int(row["N"]),
                          int(row["seed"])))
    return keys


def run_system(system, plan, esn_hparams, budget, t_start):
    data = load_system(system)
    test, calib, x0_test, x0_calib, warm_test, warm_calib = \
        test_calib_arrays(system, data)
    tv = train_var(system, data)
    ev = EVAL[system]
    done = done_keys()

    for seed in plan["seeds"]:
        X, Y, _, _ = get_pairs(system, data, seed)
        for method in plan["methods"]:
            if method == "esn":
                continue
            for N in plan["sizes"]:
                if (system, method, N, seed) in done:
                    continue
                if time.time() - t_start > budget:
                    print(f"[{system}] time budget reached")
                    return False
                # nested subsets: fixed permutation per seed, prefixes
                rng = np.random.default_rng(2000 + seed)
                perm = rng.permutation(len(X))
                idx = perm[:min(N, len(X))]
                Xn, Yn = X[idx], Y[idx]
                # validation: the pool tail (unchanged, independent of N)
                _, _, Xv, Yv = get_pairs(system, data, 0)
                t0 = time.time()
                ens, _ = train_ensemble(system, method, Xn, Yn, Xv, Yv,
                                        data["meta"], seed,
                                        M=TRAIN_CFG[system]["M"])
                tt = time.time() - t0
                members = ens.rollout(x0_test, ev["T"])
                calib_members = ens.rollout(x0_calib, ev["T"])
                res, _ = evaluate_members(system, members, test,
                                          calib_members, calib, data)
                row = dict(system=system, method=method, N=int(N), seed=seed,
                           vpt=res["vpt"], **{f"nmse@{t}": res.get(f"nmse@{t}")
                                              for t in [2.0, 5.0]},
                           coverage=res.get("coverage"),
                           crps=res.get("crps"), train_time_s=tt)
                append_csv(os.path.join(RESULTS, "e3_data_efficiency.csv"),
                           [row], fieldnames=E3_FIELDS)
                print(f"[{system}] {method} N={N} seed {seed}: "
                      f"VPT={res['vpt']:.2f}")

        # ESN with N-frame budgets (sequence learner: contiguous frames),
        # evaluated under the E1 continuation protocol (warm-up on the
        # test trajectory prefix, identical reservoir handling)
        method = "esn"
        meta = data["meta"]
        pool = data["pool"]["states"]
        n_val = meta["n_val"]
        full_train = pool[:len(pool) - n_val]
        hp = esn_hparams.get(f"esn_{system}", {})
        hp = {k: v for k, v in hp.items() if k not in ("system", "kind",
                                                       "val_nmse", "seed")}
        for N in plan["sizes"]:
            if (system, method, N, seed) in done:
                continue
            if time.time() - t_start > budget:
                print(f"[{system}] time budget reached")
                return False
            t0 = time.time()
            seq = full_train[:max(2, int(N))][:, None, :]
            from src.baselines import EchoStateNetwork
            # washout scales with the budget (max 25% of the frames): a
            # fixed 200-frame washout would leave the small-N readout with
            # almost no training rows (1 row at N=64), crippling the ESN
            # for reasons unrelated to the label budget
            m = EchoStateNetwork(seed=seed, **hp).fit_sequences(
                seq, meta["mu"], meta["sigma"],
                washout=min(200, max(1, int(N) // 4)))
            # continuation warm-up exactly as in the E1 ESN protocol
            Zw = (np.asarray(warm_test, dtype=float) - meta["mu"]) \
                / meta["sigma"]
            _, h0 = m._run_states(Zw, np.zeros((Zw.shape[1],
                                                m.p["n_reservoir"])))
            members = m.rollout(x0_test, ev["T"], h0=h0)[None]
            Zwc = (np.asarray(warm_calib, dtype=float) - meta["mu"]) \
                / meta["sigma"]
            _, h0c = m._run_states(Zwc, np.zeros((Zwc.shape[1],
                                                 m.p["n_reservoir"])))
            calib_members = m.rollout(x0_calib, ev["T"], h0=h0c)[None]
            tt = time.time() - t0
            res, _ = evaluate_members(system, members, test, calib_members,
                                      calib, data)
            row = dict(system=system, method=method, N=int(N), seed=seed,
                       vpt=res["vpt"],
                       **{f"nmse@{t}": res.get(f"nmse@{t}")
                          for t in [2.0, 5.0]},
                       coverage=res.get("coverage"),
                       crps=res.get("crps"), train_time_s=tt)
            append_csv(os.path.join(RESULTS, "e3_data_efficiency.csv"),
                       [row], fieldnames=E3_FIELDS)
            print(f"[{system}] esn N={N} seed {seed}: VPT={res['vpt']:.2f}")
    return True


def main():
    t0 = time.time()
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 480
    only = sys.argv[1] if len(sys.argv) > 1 else None
    sel = load_hparams()
    esn_hparams = apply_selected_hparams(sel)
    for system, plan in PLAN.items():
        if only and system != only:
            continue
        complete = run_system(system, plan, esn_hparams, budget, t0)
        if not complete:
            break


if __name__ == "__main__":
    main()
