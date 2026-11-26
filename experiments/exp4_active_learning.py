"""Experiment 4: pool-based active learning on Lorenz.

Strategies: random, uncertainty (ensemble spread), diversity (max-min).
Each round trains a fresh SPEC ensemble (M=3, reduced epochs) on the
labelled subset; the test metric is the VPT on the fixed E1 test set.
Early stopping uses the fixed pool-tail validation split (as in E3),
which is disjoint from the labelled pool and identical across
strategies.

Outputs: results/e4_active_learning.csv
Rows: (system, strategy, seed, round, n_labels, vpt, nmse@2.0).
Idempotent on (system, strategy, seed, round).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import EVAL, RESULTS, append_csv, test_calib_arrays
from src import metrics as MT
from src.active import al_loop
from src.data import load_system
from src.training import get_pairs

STRATEGIES = ["random", "uncertainty", "diversity"]
SEEDS = [1, 2]
N0, ROUND_SIZE, N_ROUNDS = 64, 256, 4
EPOCHS = 60

E4_FIELDS = ["system", "strategy", "seed", "round", "n_labels", "vpt",
             "nmse@2.0"]


def done_keys():
    import csv
    path = os.path.join(RESULTS, "e4_active_learning.csv")
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                keys.add((row["system"], row["strategy"], int(row["seed"]),
                          int(row["round"])))
    return keys


def main():
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 480
    t0 = time.time()
    system = "lorenz"
    data = load_system(system)
    test, _cal, x0, _x0c, _wt, _wc = test_calib_arrays(system, data)
    ev = EVAL[system]
    tv = np.asarray(data["meta"]["train_var"], dtype=float)

    # full pool of pairs (training region only, val tail excluded)
    pool = data["pool"]["states"]
    n_val = data["meta"]["n_val"]
    cut = len(pool) - n_val - 1
    pool_X, pool_Y = pool[:cut], pool[1:cut + 1]
    # fixed external early-stopping validation split (the pool tail, as
    # in E3): disjoint from the labelled pool, identical across strategies
    Xv, Yv = pool[cut:cut + n_val], pool[cut + 1:cut + n_val + 1]

    def eval_fn(ens):
        members = ens.rollout(x0, ev["T"])
        mu = members.mean(axis=0)
        curve = np.concatenate(
            [[0.0], MT.nmse_curve(mu, test, tv)])
        return dict(vpt=MT.vpt_from_curve(curve, ev["dt"]),
                    **{f"nmse@{t}": MT.nmse_at(curve, ev["dt"], t)
                       for t in [2.0]})

    done = done_keys()
    for seed in SEEDS:
        for strategy in STRATEGIES:
            rounds_needed = N_ROUNDS + 1
            if all((system, strategy, seed, r) in done
                   for r in range(rounds_needed)):
                continue
            if time.time() - t0 > budget:
                print("time budget reached")
                return
            recs = al_loop(system, data, strategy, seed, N0, N_ROUNDS,
                           ROUND_SIZE, M=3, epochs=EPOCHS,
                           eval_fn=eval_fn, pool_X=pool_X, pool_Y=pool_Y,
                           val_X=Xv, val_Y=Yv)
            rows = [r for r in recs
                    if (r["system"], r["strategy"], r["seed"],
                        r["round"]) not in done]
            append_csv(os.path.join(RESULTS, "e4_active_learning.csv"),
                       rows, fieldnames=E4_FIELDS)
            last = recs[-1]
            print(f"seed {seed} {strategy}: VPT {recs[0]['vpt']:.2f} -> "
                  f"{last['vpt']:.2f} at N={last['n_labels']}")


if __name__ == "__main__":
    main()
