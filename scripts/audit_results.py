"""Full audit: cross-check regenerated RESULTS.md claims against CSVs."""
import json
import os

import numpy as np
import pandas as pd

R = "./results"
D = "./data"

ok, fail = [], []


def check(name, cond, detail=""):
    (ok if cond else fail).append(name)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


e1 = pd.read_csv(f"{R}/e1_fidelity.csv")
e3 = pd.read_csv(f"{R}/e3_data_efficiency.csv")
e4 = pd.read_csv(f"{R}/e4_active_learning.csv")
e5 = pd.read_csv(f"{R}/e5_shift.csv")
e6 = pd.read_csv(f"{R}/e6_speedup.csv")
st = pd.read_csv(f"{R}/e7_stats_tests.csv")
ci = pd.read_csv(f"{R}/e7_bootstrap_ci.csv")
vp = pd.read_csv(f"{R}/vpt_pairs.csv")

# ---------- E1 completeness (unchanged rows survived the re-runs) ----------
for sysname, methods in {
    "lorenz": ["spec", "spec_nosym", "spec_nophys", "mlp", "aug"],
    "robertson": ["spec", "mlp"],
    "ks": ["spec", "mlp", "aug"],
    "pendulum": ["spec", "spec_nosym", "spec_nophys", "mlp"],
}.items():
    for m in methods:
        n = len(e1[(e1.system == sysname) & (e1.method == m)])
        check(f"E1 {sysname}/{m} 3 seeds", n == 3, f"(n={n})")
check("E1 row count 59", len(e1) == 59, f"(n={len(e1)})")
for sysname in ["lorenz", "ks", "pendulum"]:
    s = e1[(e1.system == sysname) & (e1.method == "spec")].sym_err.dropna()
    check(f"E1 {sysname}/spec sym_err == 0", len(s) == 3 and (s < 1e-12).all())

# ---------- E7: table medians == stats medians (all methods) ----------
mism = []
for _, r in ci.iterrows():
    if r.method == "spec":
        m = st[(st.system == r.system)].median_spec.iloc[0]
        if abs(r.median_vpt - m) > 1e-9:
            mism.append((r.system, "spec", r.median_vpt, m))
    else:
        s = st[(st.system == r.system) & (st.baseline == r.method)]
        if len(s) and abs(r.median_vpt - s.median_baseline.iloc[0]) > 1e-9:
            mism.append((r.system, r.method, r.median_vpt,
                         s.median_baseline.iloc[0]))
check("E7 bootstrap median == stats median (0 mismatches)", len(mism) == 0,
      f"(mismatches={mism})")

# ---------- E3 ----------
check("E3 48 rows", len(e3) == 48, f"(n={len(e3)})")
esn64 = e3[(e3.method == "esn") & (e3.N == 64)].vpt.mean()
check("E3 ESN N=64 non-degenerate (fair washout)", 0.3 < esn64 < 2.5,
      f"(mean VPT={esn64:.2f})")
sub = e3[(e3.N == 64) & (e3.method.isin(["spec", "mlp", "esn", "aug"]))]
piv64 = sub.groupby("method").vpt.mean()
check("E3 N=64: spec best among methods", piv64.idxmax() == "spec",
      f"({dict(piv64.round(2))})")
sub = e3[(e3.N == 256) & (e3.method.isin(["spec", "esn"]))]
piv256 = sub.groupby("method").vpt.mean()
check("E3 N=256: ESN competitive after fair washout (VPT > 3)",
      piv256.get("esn", 0) > 3, f"({dict(piv256.round(2))})")

# ---------- E4 ----------
check("E4 30 rows", len(e4) == 30, f"(n={len(e4)})")
final = e4[e4.n_labels == 1088].groupby("strategy").vpt.mean()
diff = final.get("uncertainty", np.inf) - final.get("random", 0)
check("E4 uncertainty does not meaningfully beat random (|diff| < 1)",
      abs(diff) < 1.0, f"(unc={final.get('uncertainty'):.2f}, "
      f"rand={final.get('random'):.2f})")

# ---------- E5 ----------
z = e5[(e5.system == "lorenz") & (e5.arm == "zero_shot") &
       (e5.method == "spec")].sort_values("value")
covs = list(z.coverage)
check("E5 spec coverage degrades monotonically with rho",
      all(covs[i] >= covs[i + 1] - 0.02 for i in range(len(covs) - 1)),
      f"({[round(c, 3) for c in covs]})")
ft = e5[(e5.system == "lorenz") & (e5.arm == "finetuned")]
check("E5 finetuned coverage near nominal (>= 0.85)",
      len(ft) == 1 and ft.coverage.iloc[0] >= 0.85,
      f"(cov={ft.coverage.iloc[0] if len(ft) else np.nan:.3f})")
ft_vpt = ft.vpt.iloc[0] if len(ft) else 0
zs35 = z[z.value == 35.0].vpt.iloc[0]
check("E5 finetuned improves point fidelity vs zero-shot at rho=35",
      ft_vpt > 2 * zs35, f"(ft={ft_vpt:.2f} vs zs={zs35:.2f})")

# ---------- E6 ----------
for sysname, lo, hi in [("lorenz", 5, 25), ("ks", 5, 30),
                        ("robertson", 50, 300)]:
    sub6 = e6[e6.system == sysname].set_index("method")["us_per_traj_frame"]
    ratio = sub6.iloc[1] / sub6["spec"]
    check(f"E6 {sysname} speedup in sane range [{lo},{hi}]x",
          lo <= ratio <= hi, f"(ratio={ratio:.0f}x)")

# ---------- findings ----------
for sysname in ["lorenz", "robertson", "ks", "pendulum"]:
    cov = e1[(e1.system == sysname) & (e1.method == "spec")].coverage.mean()
    check(f"Finding 1: {sysname} spec coverage 0.88-0.97", 0.88 <= cov <= 0.97,
          f"(cov={cov:.3f})")
lo = e1[e1.system == "lorenz"]
check("Finding 3: ESN VPT ~11, SPEC ~5.9 on Lorenz",
      9 <= lo[lo.method == "esn_ens"].vpt.iloc[0] <= 13
      and 4.5 <= lo[lo.method == "spec"].vpt.median() <= 6.5)
for sysname, key, field in [("lorenz", "test", "traj"),
                            ("robertson", "test", "traj")]:
    with open(f"{D}/{sysname}/meta.json") as f:
        meta = json.load(f)
    arr = np.load(f"{D}/{sysname}/{key}.npz")[field]
    zmax = np.abs((arr - np.asarray(meta["mu"])) /
                  np.asarray(meta["sigma"])).max()
    check(f"Finding 6: {sysname} max|z| < 10 (clip inactive)", zmax < 10,
          f"(max|z|={zmax:.2f})")

# ---------- data integrity ----------
with open(f"{D}/lorenz/meta.json") as f:
    meta = json.load(f)
ftarr = np.load(f"{D}/lorenz/finetune_rho35.npz")["traj"]
check("Lorenz finetune set has 17 trajectories (1 ft + 16 calib)",
      ftarr.shape == (1001, 17, 3), f"(shape={ftarr.shape})")
check("meta n_finetune_traj recorded", meta.get("n_finetune_traj") == 17)

# determinism spot-check: regenerated pool/test files match the DATACARD
card = open(f"{D}/DATACARD.md").read()
import hashlib
def h(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
for name in ["pool", "test", "calib"]:
    d = h(f"{D}/lorenz/{name}.npz")
    check(f"DATACARD checksum matches file: lorenz/{name}", d in card)

print(f"\n==== {len(ok)} PASS, {len(fail)} FAIL ====")
for f_ in fail:
    print("  FAILED:", f_)
