"""Experiment 7: statistics for the E1 comparison.

Per system: paired Wilcoxon signed-rank tests of SPEC per-trajectory VPT
against every other method (same test trajectories, pairing by
trajectory; SPEC per-seed trajectories are averaged over seeds first),
with Holm correction across the comparisons within a system.
Bootstrap 95% CIs on the median VPT of every method, computed on the
same seed-averaged per-trajectory vectors (trajectories resampled
jointly), so the reported table medians match the test statistics.

Outputs: results/e7_stats_tests.csv, results/e7_bootstrap_ci.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import RESULTS, append_csv

T_FIELDS = ["system", "spec_variant", "baseline", "n_pairs", "wilcoxon_p",
            "holm_p", "spec_better", "median_spec", "median_baseline",
            "cliffhedges"]
B_FIELDS = ["system", "method", "median_vpt", "ci_low", "ci_high", "n"]

N_BOOT = 2000


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, pvals[i] * (m - rank))
        adj[i] = min(1.0, running)
    return adj


def cliffhedges(x, y):
    """Cliff's delta-style dominance measure for paired samples."""
    d = x - y
    return float(np.mean(np.sign(d)))


def run_system(system, spec_variant="spec"):
    import pandas as pd
    vp = pd.read_csv(os.path.join(RESULTS, "vpt_pairs.csv"))
    vp = vp[vp.system == system]
    spec = vp[vp.method == spec_variant]
    if len(spec) == 0:
        print(f"[{system}] no {spec_variant} rows")
        return
    # average SPEC per-trajectory VPT over seeds -> (n_traj,)
    seeds = sorted(spec.seed.unique())
    # align trajectories across seeds by order within each seed
    per_seed = [spec[spec.seed == s].vpt.to_numpy() for s in seeds]
    n_traj = min(len(p) for p in per_seed)
    spec_vec = np.mean([p[:n_traj] for p in per_seed], axis=0)

    rows = []
    baselines = [m for m in vp.method.unique() if m != spec_variant]
    pvals, names = [], []
    for m in baselines:
        b = vp[vp.method == m]
        # baselines: single row set (seed 0) or multi-seed -> average
        bseeds = sorted(b.seed.unique())
        per_b = [b[b.seed == s].vpt.to_numpy() for s in bseeds]
        nb = min(len(p) for p in per_b)
        b_vec = np.mean([p[:nb] for p in per_b], axis=0)
        n = min(n_traj, nb)
        x, yv = spec_vec[:n], b_vec[:n]
        try:
            res = stats.wilcoxon(x, yv, alternative="greater",
                                 zero_method="pratt")
            p = float(res.pvalue)
        except ValueError:
            p = 1.0
        rows.append(dict(system=system, spec_variant=spec_variant,
                         baseline=m, n_pairs=int(n), wilcoxon_p=p,
                         median_spec=float(np.median(x)),
                         median_baseline=float(np.median(yv)),
                         cliffhedges=cliffhedges(x, yv)))
        pvals.append(p)
        names.append(m)
    if pvals:
        adj = holm(np.array(pvals))
        for r, a in zip(rows, adj):
            r["holm_p"] = float(a)
            r["spec_better"] = bool(r["median_spec"] > r["median_baseline"])
    append_csv(os.path.join(RESULTS, "e7_stats_tests.csv"), rows,
               fieldnames=T_FIELDS)
    for r in rows:
        print(f"[{system}] spec vs {r['baseline']:14s}: p_holm="
              f"{r['holm_p']:.3g}  med {r['median_spec']:.2f} vs "
              f"{r['median_baseline']:.2f} ({'SPEC>' if r['spec_better'] else ''})")

    # bootstrap CIs on median VPT per method
    #
    # The CI is taken on the SAME per-trajectory, seed-averaged vector the
    # Wilcoxon test uses: trajectories are resampled jointly (with
    # replacement) and the seed-average is recomputed per resample, so the
    # correlation between seeds evaluated on the same test trajectories is
    # respected and the table median coincides exactly with the
    # median_baseline/median_spec of the significance tests.
    rng = np.random.default_rng(1234)
    brows = []
    for m in [spec_variant] + baselines:
        b = vp[vp.method == m]
        if len(b) == 0:
            continue
        bseeds = sorted(b.seed.unique())
        per_b = [b[b.seed == s].vpt.to_numpy() for s in bseeds]
        nb = min(len(p) for p in per_b)
        vec = np.mean([p[:nb] for p in per_b], axis=0)   # (n_traj,)
        meds = np.array([np.median(vec[rng.integers(0, nb, nb)])
                         for _ in range(N_BOOT)])
        brows.append(dict(system=system, method=m,
                          median_vpt=float(np.median(vec)),
                          ci_low=float(np.quantile(meds, 0.025)),
                          ci_high=float(np.quantile(meds, 0.975)),
                          n=int(nb)))
    append_csv(os.path.join(RESULTS, "e7_bootstrap_ci.csv"), brows,
               fieldnames=B_FIELDS)


def main():
    for system in ["lorenz", "robertson", "ks", "pendulum"]:
        run_system(system)
    print("stats written")


if __name__ == "__main__":
    main()
