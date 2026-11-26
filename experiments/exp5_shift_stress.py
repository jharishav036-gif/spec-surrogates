"""Experiment 5: distribution-shift stress tests.

Zero-shot evaluation of models trained at the nominal parameter on the
shifted test sets (Lorenz rho in {13, 24.5, 35, 40, 50}, KS domain
length L in {16, 32}, Robertson k1 in {0.02, 0.08}), plus a fine-tuning
recovery arm for Lorenz rho = 35.

Conformal calibration under shift: for zero-shot arms the calibration
set stays at the nominal parameter (testing whether the finite-sample
guarantee transfers when exchangeability breaks); for the fine-tuned arm
calibration is refreshed on 16 held-out trajectories at the shifted
parameter (rho=35, independent seeds, disjoint from the fine-tuning
source trajectory), so the conformal quantiles are computed from a
usable sample size instead of a single trajectory.

Outputs: results/e5_shift.csv  -  idempotent on the row key.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (EVAL, RESULTS, append_csv, esn_rollouts,
                                evaluate_members, test_calib_arrays)
from experiments.exp1_fidelity_calibration import load_hparams, \
    apply_selected_hparams
from src.data import load_system
from src.training import TRAIN_CFG, get_pairs, train_ensemble

E5_FIELDS = ["system", "method", "arm", "param", "value", "seed", "vpt",
             "nmse@2.0", "nmse@5.0", "coverage", "crps"]

SHIFTS = {
    "lorenz": dict(param="rho", values=[13.0, 24.5, 35.0, 40.0, 50.0],
                   methods=["spec", "mlp", "esn"],
                   fname=lambda v: f"test_rho{v}"),
    "ks": dict(param="L", values=[16.0, 32.0], methods=["spec", "mlp"],
               fname=lambda v: f"test_L{v}"),
    "robertson": dict(param="k1", values=[0.02, 0.08],
                      methods=["spec", "mlp"],
                      fname=lambda v: f"test_k1_{v}"),
}

FT = dict(n_train_frames=599, n_pairs=512, epochs=40, lr=1e-4)


def done_keys():
    import csv
    path = os.path.join(RESULTS, "e5_shift.csv")
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                keys.add((row["system"], row["method"], row["arm"],
                          row["param"], float(row["value"]),
                          int(row["seed"])))
    return keys


def finetune_ensemble(ens, X, Y, Xv, Yv, epochs, lr, batch=256, wd=1e-5):
    """Continue training an existing ensemble on new pairs (transfer).

    Per member: AdamW at a reduced learning rate, gradient clipping as in
    the base training, best-validation-state restore.
    """
    import copy

    import torch
    Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    Yt = torch.as_tensor(np.asarray(Y), dtype=torch.float32)
    Xvt = torch.as_tensor(np.asarray(Xv), dtype=torch.float32)
    Yvt = torch.as_tensor(np.asarray(Yv), dtype=torch.float32)
    for net in ens.nets:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        best, best_state = float("inf"), None
        for _ep in range(epochs):
            net.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), batch):
                sel = perm[i:i + batch]
                xb, yb = Xt[sel], Yt[sel]
                opt.zero_grad()
                loss = (net(xb) - yb).pow(2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                v = (net(Xvt) - Yvt).pow(2).mean().item()
            if v < best - 1e-12:
                best, best_state = v, copy.deepcopy(net.state_dict())
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
    return ens


def shift_arrays(system, traj):
    """Continuation arrays from a shifted test trajectory."""
    ev = EVAL[system]
    w, T = ev["warm"], ev["T"]
    traj = np.asarray(traj[:w + 1 + T], dtype=np.float64)
    x0 = traj[w].copy()
    truth = traj[w + 1:]
    warm = traj[:w].copy() if w else None
    return truth, x0, warm


def append_row(system, method, arm, param, value, res):
    row = dict(system=system, method=method, arm=arm, param=param,
               value=value, seed=1, vpt=res["vpt"],
               **{f"nmse@{t}": res.get(f"nmse@{t}") for t in [2.0, 5.0]},
               coverage=res.get("coverage"), crps=res.get("crps"))
    append_csv(os.path.join(RESULTS, "e5_shift.csv"), [row],
               fieldnames=E5_FIELDS)
    print(f"[{system}] {method} {arm} {param}={value}: VPT={res['vpt']:.2f} "
          f"cov={res.get('coverage', float('nan')):.3f}")


def method_rows_done(done, system, method, spec):
    """All zero-shot rows (+ ft arm when applicable) already present?"""
    for v in spec["values"]:
        if (system, method, "zero_shot", spec["param"], v, 1) not in done:
            return False
    if system == "lorenz" and method == "spec":
        if ("lorenz", "spec", "finetuned", "rho", 35.0, 1) not in done:
            return False
    return True


def run_system(system, spec, esn_hparams, budget, t0):
    data = load_system(system)
    ev = EVAL[system]
    _test, calib, _x0t, x0_calib, _wt, warm_calib = \
        test_calib_arrays(system, data)
    done = done_keys()

    for method in spec["methods"]:
        if method_rows_done(done, system, method, spec):
            continue
        if time.time() - t0 > budget:
            print(f"[{system}] time budget reached")
            return False

        ens = None
        calib_members = None
        hp = None
        if method == "esn":
            hp = esn_hparams.get(f"esn_{system}", {})
            hp = {k: v for k, v in hp.items() if k not in ("system", "kind",
                                                           "val_nmse",
                                                           "seed")}
        else:
            X, Y, Xv, Yv = get_pairs(system, data, 1)
            ens, _ = train_ensemble(system, method, X, Y, Xv, Yv,
                                    data["meta"], 1,
                                    M=TRAIN_CFG[system]["M"])
            calib_members = ens.rollout(x0_calib, ev["T"])

        for v in spec["values"]:
            if (system, method, "zero_shot", spec["param"], v, 1) in done:
                continue
            traj = data[spec["fname"](v)]["traj"]
            truth, x0, warm = shift_arrays(system, traj)
            if method == "esn":
                members = esn_rollouts(system, data, x0, [1], hp,
                                       warm_seqs=warm)
                calib_members = esn_rollouts(system, data, x0_calib, [1], hp,
                                             warm_seqs=warm_calib)
            else:
                members = ens.rollout(x0, ev["T"])
            res, _ = evaluate_members(system, members, truth,
                                      calib_members, calib, data)
            append_row(system, method, "zero_shot", spec["param"], v, res)

        # ---- fine-tuning recovery arm (Lorenz rho = 35, spec only) ----
        if system == "lorenz" and method == "spec":
            if ("lorenz", "spec", "finetuned", "rho", 35.0, 1) in done:
                continue
            if time.time() - t0 > budget:
                print(f"[{system}] time budget reached (before ft arm)")
                return False
            ft_all = np.asarray(data["finetune_rho35"]["traj"],
                                dtype=np.float64)  # (1001, 17, 3)
            ft_traj = ft_all[:, :1]        # trajectory 0: fine-tuning source
            ft_calib_trajs = ft_all[:, 1:]  # trajs 1-16: held-out calibration
            # fine-tune pairs: frames [0, FT.n_train_frames) of traj 0
            Xft = ft_traj[:FT["n_train_frames"]].reshape(-1, 3).copy()
            Yft = ft_traj[1:FT["n_train_frames"] + 1].reshape(-1, 3).copy()
            rng = np.random.default_rng(31337)
            idx = rng.permutation(len(Xft))[:FT["n_pairs"]]
            Xf, Yf = Xft[idx[:-64]], Yft[idx[:-64]]
            Xv_ft, Yv_ft = Xft[idx[-64:]], Yft[idx[-64:]]
            # true fine-tuning: continue training the NOMINAL seed-1 model
            # (transfer) on the shifted-parameter pairs
            ens_ft = finetune_ensemble(ens, Xf, Yf, Xv_ft, Yv_ft,
                                       epochs=FT["epochs"], lr=FT["lr"])
            # conformal calibration refreshed on the 16 held-out
            # shifted-parameter trajectories (continuation protocol,
            # same warm-up/T as the nominal calibration set)
            w = ev["warm"]
            x0_ftc = ft_calib_trajs[w]                  # (16, 3)
            calib_truth_ft = ft_calib_trajs[w + 1:]     # (800, 16, 3)
            calib_members_ft = ens_ft.rollout(
                x0_ftc, len(calib_truth_ft))
            traj35 = data["test_rho35.0"]["traj"]
            truth35, x0_35, _warm = shift_arrays("lorenz", traj35)
            members35 = ens_ft.rollout(x0_35, ev["T"])
            res, _ = evaluate_members("lorenz", members35, truth35,
                                      calib_members_ft, calib_truth_ft,
                                      data)
            append_row("lorenz", "spec", "finetuned", "rho", 35.0, res)
    return True


def main():
    t0 = time.time()
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 480
    only = sys.argv[1] if len(sys.argv) > 1 else None
    sel = load_hparams()
    esn_hparams = apply_selected_hparams(sel)
    for system, spec in SHIFTS.items():
        if only and system != only:
            continue
        complete = run_system(system, spec, esn_hparams, budget, t0)
        if not complete:
            break


if __name__ == "__main__":
    main()
