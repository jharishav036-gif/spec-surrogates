"""Experiment 1 + 2: rollout fidelity and uncertainty calibration across
systems, methods, and seeds.

Outputs
-------
results/e1_fidelity.csv       one row per (system, method, seed) with all
                              metrics (fidelity + calibration + structural)
results/curves/<system>_<method>.npz   NMSE and coverage-vs-horizon curves
                              for the median seed (figure input)
results/rollout_examples/...  member rollouts + conformal intervals for the
                              median seed (figure input)
results/vpt_pairs.csv         per-trajectory VPT for paired statistics

Idempotent: rows already present in the CSV are skipped on restart.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import (EVAL, RESULTS, append_csv, dmd_rollout,
                                esn_rollouts, eval_network_method,
                                evaluate_members, ks_integrator_stride_rollout,
                                persistence_rollout, rk4_stride_rollout,
                                robertson_rk4_stride_rollout, save_json,
                                test_calib_arrays, train_var,
                                verlet_stride_rollout)
from src import conformal as CF
from src import metrics as MT
from src.data import load_system
from src.training import TRAIN_CFG, get_pairs

CURVES = os.path.join(RESULTS, "curves")
os.makedirs(CURVES, exist_ok=True)

PLAN = {
    "lorenz": dict(net=["spec", "spec_nosym", "spec_nophys", "mlp", "aug"],
                   seeds=[1, 2, 3], M=5,
                   classic=["persistence", "dmd", "rk4_stride"],
                   esn=True),
    "robertson": dict(net=["spec", "mlp"], seeds=[1, 2, 3], M=5,
                      classic=["persistence", "dmd", "rk4log"],
                      esn=True),
    "ks": dict(net=["spec", "mlp", "aug"], seeds=[1, 2, 3], M=3,
               classic=["persistence", "dmd", "ifrk4_stride", "rk4_stride_ks"],
               esn=True),
    "pendulum": dict(net=["spec", "spec_nosym", "spec_nophys", "mlp"],
                     seeds=[1, 2, 3], M=5,
                     classic=["persistence", "dmd", "verlet"],
                     esn=True),
}


def done_keys():
    """(system, method, seed) rows already present in the results CSV."""
    import csv
    path = os.path.join(RESULTS, "e1_fidelity.csv")
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                keys.add((row["system"], row["method"], int(row["seed"])))
    return keys


E1_FIELDS = ["system", "method", "seed", "vpt", "vpt_half",
             "nmse@1.0", "nmse@2.0", "nmse@5.0", "nmse@10.0",
             "nmse@20.0", "nmse@30.0", "nmse@60.0", "nmse@120.0",
             "nmse_rollout", "diverged", "coverage", "coverage_joint",
             "width", "crps", "train_time_s", "n_params", "sym_err",
             "energy_drift", "cons_err"]
VPT_FIELDS = ["system", "method", "seed", "vpt"]


def load_hparams():
    path = os.path.join(RESULTS, "hparams_selected.json")
    if os.path.exists(path):
        import json
        with open(path) as f:
            return json.load(f)
    return {}


def apply_selected_hparams(sel):
    for sysname in ("lorenz", "pendulum"):
        b = sel.get(sysname)
        if b:
            TRAIN_CFG[sysname]["lambda_phys"] = b["lam"]
            TRAIN_CFG[sysname]["core_kwargs"]["hidden"] = int(b["width"])
    return {k: v for k, v in sel.items() if k.startswith("esn_")}


def per_traj_vpt(members, truth, tv, dt):
    mu = members.mean(axis=0)
    err = (mu - truth) ** 2
    curves = err.sum(axis=-1) / float(np.sum(tv))   # (T, n)
    # horizon-0 row is exact (identity prediction); index i <-> horizon i*dt
    curves = np.vstack([np.zeros((1, curves.shape[1])), curves])
    return np.array([MT.vpt_from_curve(curves[:, i], dt) for i in
                     range(curves.shape[1])])


def classic_rollout(system, method, data, x0):
    X, Y, _, _ = get_pairs(system, data, 0)
    if method == "persistence":
        return persistence_rollout(system, data, x0)
    if method == "dmd":
        return dmd_rollout(system, data, X, Y, x0)
    if method == "rk4_stride":
        return rk4_stride_rollout(system, data, x0)
    if method == "rk4log":
        return robertson_rk4_stride_rollout(data, x0)
    if method == "verlet":
        return verlet_stride_rollout(data, x0)
    if method == "ifrk4_stride":
        return ks_integrator_stride_rollout(data, x0, scheme="ifrk4")
    if method == "rk4_stride_ks":
        return ks_integrator_stride_rollout(data, x0, scheme="rk4")
    raise ValueError(method)


def run_system(system, plan, esn_hparams, budget=480,
               t_start=None):
    t_start = t_start or time.time()
    data = load_system(system)
    test, calib, x0_test, x0_calib, warm_test, warm_calib = \
        test_calib_arrays(system, data)
    tv = train_var(system, data)
    ev = EVAL[system]
    done = done_keys()

    # ---- deterministic classical baselines (seed 0, one row each) ----
    for method in plan["classic"]:
        if (system, method, 0) in done:
            continue
        members = classic_rollout(system, method, data, x0_test)
        calib_members = classic_rollout(system, method, data, x0_calib)
        res, curve = evaluate_members(system, members, test, calib_members,
                                      calib, data)
        res.update(system=system, method=method, seed=0)
        append_csv(os.path.join(RESULTS, "e1_fidelity.csv"), [res],
                   fieldnames=E1_FIELDS)
        append_csv(os.path.join(RESULTS, "vpt_pairs.csv"),
                   [dict(system=system, method=method, seed=0, vpt=v)
                    for v in per_traj_vpt(members, test, tv, ev["dt"])],
                   fieldnames=VPT_FIELDS)
        np.savez_compressed(
            os.path.join(CURVES, f"{system}_{method}.npz"),
            nmse=curve, seed=0,
            coverage=np.full(len(curve), np.nan))
        print(f"[{system}] {method}: VPT={res['vpt']:.2f} "
              f"nmse_rollout={res['nmse_rollout']:.3g}")

    # ---- echo-state networks: a 3-seed reservoir ensemble ----
    if plan.get("esn") and (system, "esn_ens", 0) not in done:
        hp = esn_hparams.get(f"esn_{system}", {})
        hp = {k: v for k, v in hp.items() if k not in ("system", "kind",
                                                       "val_nmse", "seed")}
        ens_members = esn_rollouts(system, data, x0_test, [1, 2, 3], hp,
                                   warm_seqs=warm_test)
        ens_calib = esn_rollouts(system, data, x0_calib, [1, 2, 3], hp,
                                 warm_seqs=warm_calib)
        res, curve = evaluate_members(system, ens_members, test, ens_calib,
                                      calib, data)
        res.update(system=system, method="esn_ens", seed=0)
        append_csv(os.path.join(RESULTS, "e1_fidelity.csv"), [res],
                   fieldnames=E1_FIELDS)
        append_csv(os.path.join(RESULTS, "vpt_pairs.csv"),
                   [dict(system=system, method="esn_ens", seed=0, vpt=v)
                    for v in per_traj_vpt(ens_members, test, tv, ev["dt"])],
                   fieldnames=VPT_FIELDS)
        np.savez_compressed(os.path.join(CURVES, f"{system}_esn.npz"),
                            nmse=curve, seed=0, coverage=np.full_like(
                                curve, np.nan))
        print(f"[{system}] esn_ens: VPT={res['vpt']:.2f} "
              f"cov={res.get('coverage', float('nan')):.3f}")

    # ---- network methods ----
    for method in plan["net"]:
        rows = []
        for seed in plan["seeds"]:
            if (system, method, seed) in done:
                continue
            if time.time() - t_start > budget:
                print(f"[{system}] time budget reached, stopping cleanly")
                return False
            res, ens, members = eval_network_method(system, method, data,
                                                     seed)
            res["system"] = system
            rows.append(res)
            append_csv(os.path.join(RESULTS, "e1_fidelity.csv"), [res],
                       fieldnames=E1_FIELDS)
            append_csv(os.path.join(RESULTS, "vpt_pairs.csv"),
                       [dict(system=system, method=method, seed=seed,
                             vpt=v) for v in per_traj_vpt(members, test,
                                                          tv, ev["dt"])],
                       fieldnames=VPT_FIELDS)
            print(f"[{system}] {method} seed {seed}: "
                  f"VPT={res['vpt']:.2f} cov={res.get('coverage', np.nan):.3f}"
                  f" sym={res.get('sym_err', np.nan):.1e}")
        # median seed curves + rollout example for figures
        vp = [r["vpt"] for r in rows]
        if not vp:
            continue          # method already complete from earlier chunks
        med = int(np.argsort(vp)[len(vp) // 2])
        med_row = rows[med]
        c = med_row["_curves"]
        np.savez_compressed(
            os.path.join(CURVES, f"{system}_{method}.npz"),
            nmse=c["nmse"], coverage=c["coverage"], spread=c["spread"],
            seed=plan["seeds"][med])
        if method in ("spec", "mlp"):
            np.savez_compressed(
                os.path.join(RESULTS, "rollout_examples",
                             f"{system}_{method}.npz"),
                members=c["members"][:, :, :3], truth=c["truth"][:, :3],
                nmse=c["nmse"], seed=plan["seeds"][med])
    return True


def main():
    import time
    t0 = time.time()
    sel = load_hparams()
    esn_hparams = apply_selected_hparams(sel)
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 480
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for system, plan in PLAN.items():
        if only and system != only:
            continue
        complete = run_system(system, plan, esn_hparams,
                              budget=budget, t_start=t0)
        if not complete:
            break


if __name__ == "__main__":
    main()
