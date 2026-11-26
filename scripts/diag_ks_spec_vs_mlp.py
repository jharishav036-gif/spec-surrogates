"""Diagnostic: compare SPEC (group-averaged) vs MLP (plain) on KS with
identical budget and seeds; print single-step val loss, one-step test
error, and short-rollout NMSE per member."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_system
from src.training import get_pairs, train_ensemble
from experiments.common import test_calib_arrays, train_var
from src import metrics as MT
import torch

data = load_system("ks")
X, Y, Xv, Yv = get_pairs("ks", data, 1)
test, _cal, x0, _x0c, _wt, _wc = test_calib_arrays("ks", data)
tv = train_var("ks", data)

for method in ["spec", "mlp"]:
    ens, hist = train_ensemble("ks", method, X, Y, Xv, Yv, data["meta"],
                               seed=1, M=1, quiet=False)
    val = [h["val"] for h in hist]
    with torch.no_grad():
        xt = torch.as_tensor(x0, dtype=torch.float32)
        pred1 = ens.nets[0](xt).numpy()
    onestep = MT.nmse_curve(pred1[None], test[:1], tv)[0]
    roll = ens.rollout(x0, 80, member=0)
    curve = np.concatenate([[0.0], MT.nmse_curve(roll, test[:80], tv)])
    print(f"\n=== {method} seed1 member0 ===")
    print(f"best val (normalized 1-step MSE): {val[0]:.3e}")
    print(f"1-step test NMSE: {onestep:.3e}")
    for t in [1.0, 2.5, 5.0, 10.0, 15.0, 20.0]:
        print(f"  rollout NMSE @t={t:4.1f}: {curve[int(t/0.25)]:.4g}")
