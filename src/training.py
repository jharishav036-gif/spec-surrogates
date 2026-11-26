"""Training pipeline: pair sampling, physics-informed losses, ensembles.

Method tags used throughout the experiments
-------------------------------------------
spec        full SPEC: architectural equivariance + physics prior + ensemble
            (+ exact conservation projection for Robertson)
spec_nosym  physics prior, no symmetry wrapper
spec_nophys symmetry wrapper, no physics prior
mlp         plain network (no symmetry, no physics) - the ablated SPEC
aug         plain network trained on the group orbit of every batch
            (data augmentation instead of architectural equivariance)

Physics priors
--------------
vector_field (Lorenz): penalises (F(x) - x - dt f(x)) on training states;
            f is the analytic right-hand side, so the term is free.
energy (pendulum): penalises the Hamiltonian drift H(F(x)) - H(x).
conservation (Robertson): architectural projection (exact), no lambda.

Hyper-parameters are fixed a priori (documented in hparams.json) after a
validation-split grid for the physics weights; no test data is used for
model selection anywhere in the pipeline.
"""

from __future__ import annotations

import copy
import json
import os
import time

import numpy as np
import torch

from . import systems as S
from .models import ConservationFlowMap, FlowMap, FlowEnsemble, count_parameters
from .symmetries import GroupAction

TRAIN_CFG = {
    "lorenz": dict(core="mlp", core_kwargs=dict(hidden=128, depth=3),
                   lr=1e-3, wd=1e-5, batch=256, epochs=150, patience=40,
                   M=5, n_train=8192, lambda_phys=0.2, phys="vector_field"),
    "robertson": dict(core="mlp", core_kwargs=dict(hidden=128, depth=3),
                      lr=1e-3, wd=1e-5, batch=256, epochs=300, patience=60,
                      M=5, n_train=None, phys="conservation"),
    "ks": dict(core="conv", core_kwargs=dict(channels=16, depth=3, kernel=7),
               lr=1e-3, wd=1e-5, batch=64, epochs=150, patience=40,
               M=3, n_train=4096, phys=None),
    "pendulum": dict(core="mlp", core_kwargs=dict(hidden=128, depth=3),
                     lr=1e-3, wd=1e-5, batch=256, epochs=150, patience=40,
                     M=5, n_train=8192, lambda_phys=0.5, phys="energy"),
}


def method_flags(method: str) -> dict:
    return {
        "use_group": method in ("spec", "spec_nophys", "aug_orbit"),
        "use_phys": method in ("spec", "spec_nosym"),
        "augment": method == "aug",
        "conservation": method == "spec",
    }


def make_net(system: str, method: str, meta: dict, cfg: dict | None = None):
    cfg = cfg or TRAIN_CFG[system]
    mu = np.asarray(meta["mu"], dtype=float)
    sd = np.asarray(meta["sigma"], dtype=float)
    flags = method_flags(method)
    group = None
    if flags["use_group"] and system in ("lorenz", "ks", "pendulum"):
        from .data import LORENZ, KS, PENDULUM
        group = {"lorenz": LORENZ["group"], "ks": KS["group"],
                 "pendulum": PENDULUM["group"]}[system]
    if system == "robertson" and flags["conservation"]:
        return ConservationFlowMap(mu, sd, core="mlp",
                                    core_kwargs=cfg["core_kwargs"])
    return FlowMap(mu, sd, group=group, core=cfg["core"],
                   core_kwargs=cfg["core_kwargs"])


# --------------------------------------------------------------------------- #
# Pair extraction (anti-leakage: validation is the pool tail)
# --------------------------------------------------------------------------- #


def get_pairs(system: str, data: dict, seed: int):
    meta = data["meta"]
    if system == "lorenz":
        pool = data["pool"]["states"]
        n_val = meta["n_val"]
        cut = len(pool) - n_val - 1
        rng = np.random.default_rng(1000 + seed)
        n_train = TRAIN_CFG[system]["n_train"]
        idx = rng.choice(cut, size=min(n_train, cut), replace=False)
        X = pool[idx]
        Y = pool[idx + 1]
        Xv = pool[cut:cut + n_val]
        Yv = pool[cut + 1:cut + n_val + 1]
    elif system == "ks":
        pool = data["pool"]["states"]
        n_val = meta["n_val"]
        cut = len(pool) - n_val - 1
        rng = np.random.default_rng(1000 + seed)
        n_train = TRAIN_CFG[system]["n_train"]
        idx = rng.choice(cut, size=min(n_train, cut), replace=False)
        X = pool[idx]
        Y = pool[idx + 1]
        Xv = pool[cut:cut + n_val]
        Yv = pool[cut + 1:cut + n_val + 1]
    elif system == "robertson":
        pool = data["pool"]["traj"]
        val = data["val"]["traj"]
        X = pool[:-1].reshape(-1, 3)
        Y = pool[1:].reshape(-1, 3)
        Xv = val[:-1].reshape(-1, 3)
        Yv = val[1:].reshape(-1, 3)
    elif system == "pendulum":
        pool = data["pool"]["traj"]
        Xall = pool[:-1].reshape(-1, 3)
        Yall = pool[1:].reshape(-1, 3)
        rng = np.random.default_rng(1000 + seed)
        n_train = TRAIN_CFG[system]["n_train"]
        idx = rng.choice(len(Xall), size=n_train, replace=False)
        X, Y = Xall[idx], Yall[idx]
        val = data["val"]["traj"]
        Xv = val[:-1].reshape(-1, 3)
        Yv = val[1:].reshape(-1, 3)
    else:
        raise ValueError(system)
    return X, Y, Xv, Yv


# --------------------------------------------------------------------------- #
# Physics-informed loss terms
# --------------------------------------------------------------------------- #


def _phys_term(system: str, net, xb, pred, meta, cfg):
    if cfg.get("phys") in ("vector_field", "vector_field_euler"):
        # Flow-consistent target: the fourth-order accurate one-step flow
        # computed from the analytic RHS at the batch states (four RHS
        # evaluations, negligible cost). A first-order (Euler) target was
        # evaluated and rejected on validation data: it biases the map away
        # from the O(dt^2) curvature of the true flow (see
        # results/hparam_selection.csv). The "vector_field_euler" variant
        # is that negative control, kept so the comparison regenerates.
        dt = meta["dt"]

        def f(z):
            return S.lorenz_rhs(z, meta["sys_sigma"], meta["sys_rho"],
                                meta["sys_beta"])

        with torch.no_grad():
            x = xb.detach().numpy()
            if cfg.get("phys") == "vector_field_euler":
                target_np = x + dt * f(x)          # first-order (Euler)
            else:
                k1 = f(x)
                k2 = f(x + 0.5 * dt * k1)
                k3 = f(x + 0.5 * dt * k2)
                k4 = f(x + dt * k3)
                target_np = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            target = torch.as_tensor(target_np, dtype=torch.float32)
        resid = pred - target
        sd = torch.as_tensor(np.asarray(meta["sigma"]), dtype=torch.float32)
        return (resid / sd).pow(2).mean()
    if cfg.get("phys") == "energy":
        # pendulum in (s, c, p) coordinates: H = p^2/2 + 1 - c
        H_pred = 0.5 * pred[:, 2] ** 2 + (1.0 - pred[:, 1])
        H_true = 0.5 * xb[:, 2] ** 2 + (1.0 - xb[:, 1])
        return (H_pred - H_true).pow(2).mean()
    return torch.tensor(0.0)


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #


def train_member(system, method, X, Y, Xv, Yv, meta, seed, member,
                 cfg=None, lam_override=None, quiet=True):
    cfg = cfg or TRAIN_CFG[system]
    flags = method_flags(method)
    torch.manual_seed(seed * 1000 + member)
    np.random.seed((seed * 1000 + member) % (2 ** 31 - 1))
    net = make_net(system, method, meta, cfg)
    if system == "ks":
        group = None  # handled inside FlowMap
    Xt = torch.as_tensor(X, dtype=torch.float32)
    Yt = torch.as_tensor(Y, dtype=torch.float32)
    Xvt = torch.as_tensor(Xv, dtype=torch.float32)
    Yvt = torch.as_tensor(Yv, dtype=torch.float32)
    lam = cfg.get("lambda_phys", 0.0) if flags["use_phys"] else 0.0
    if lam_override is not None:
        lam = lam_override
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg["epochs"])
    n = len(Xt)
    best_val, best_state, bad = float("inf"), None, 0
    hist = []
    t0 = time.time()
    for epoch in range(cfg["epochs"]):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            xb, yb = Xt[idx], Yt[idx]
            if flags["augment"] and system in ("lorenz", "ks", "pendulum"):
                from .data import LORENZ, KS, PENDULUM
                group = {"lorenz": LORENZ["group"], "ks": KS["group"],
                         "pendulum": PENDULUM["group"]}[system]
                gxb = torch.as_tensor(group.apply(X[idx], 1),
                                      dtype=torch.float32)
                gyb = torch.as_tensor(group.apply(Y[idx], 1),
                                      dtype=torch.float32)
                xb = torch.cat([xb, gxb])
                yb = torch.cat([yb, gyb])
            opt.zero_grad()
            pred = net(xb)
            loss = (pred - yb).pow(2).mean()
            if lam > 0:
                loss = loss + lam * _phys_term(system, net, xb, pred, meta,
                                               cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            vloss = (net(Xvt) - Yvt).pow(2).mean().item()
        hist.append(vloss)
        if vloss < best_val - 1e-12:
            best_val, bad = vloss, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    if not quiet:
        print(f"  member {member}: best val {best_val:.3e} "
              f"({time.time() - t0:.1f}s, {len(hist)} epochs)")
    return net, {"val": best_val, "epochs": len(hist),
                 "params": count_parameters(net)}


def train_ensemble(system, method, X, Y, Xv, Yv, meta, seed,
                   M=None, cfg=None, quiet=True):
    cfg = cfg or TRAIN_CFG[system]
    M = M or cfg["M"]
    nets = []
    hist = []
    for m in range(M):
        net, h = train_member(system, method, X, Y, Xv, Yv, meta, seed, m,
                              cfg=cfg, quiet=quiet)
        nets.append(net)
        hist.append(h)
    return FlowEnsemble(nets), hist


def dump_hparams(path="hparams.json"):
    cfg = {k: {kk: vv for kk, vv in v.items()}
           for k, v in TRAIN_CFG.items()}
    cfg["_method_flags"] = {m: method_flags(m) for m in
                            ["spec", "spec_nosym", "spec_nophys", "mlp", "aug"]}
    cfg["_selection_protocol"] = (
        "Hidden size/depth/lr fixed after a small grid on the Lorenz "
        "validation split; physics weights lambda selected on validation "
        "splits per system; identical budgets for all network methods; "
        "ESN hyper-parameters grid-searched on validation splits only.")
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
