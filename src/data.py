"""Dataset generation, splits, and the data card.

Split discipline (anti-leakage protocol, audited in tests):
  * The training pool is a disjoint trajectory (or set of trajectories)
    from the calibration and test sets, generated with independent seeds.
  * For systems with a single long pool trajectory, the validation split
    is the contiguous *tail* of the pool (time-ordered split), never used
    for training-pair sampling.
  * Normalisation statistics are computed on the training region only.
  * Distribution-shift test sets use new trajectories at shifted
    parameters, never seen in any form during training or calibration.

All datasets are deterministic given the seeds hardcoded below; the data
card records generation parameters, shapes, and SHA-256 checksums.
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from . import systems as S
from .symmetries import DiagonalReflection, KSFlip, Negation, \
    symmetry_aware_stats

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

LORENZ = dict(
    dt=0.1, substeps=50, sigma=10.0, rho=28.0, beta=8.0 / 3.0,
    n_pool=10_000, pool_burn=300, n_val=1_000,
    n_calib_traj=24, n_test_traj=20, n_frames_traj=1_001, traj_burn=100,
    shift_rhos=[13.0, 24.5, 35.0, 40.0, 50.0],
    group=DiagonalReflection([-1.0, -1.0, 1.0]),
    # fine-tune set at rho=35: trajectory 0 is the fine-tuning source,
    # trajectories 1..16 are a held-out shifted-parameter calibration set
    # for the E5 recovery arm (16 trajectories give a usable split-conformal
    # quantile; a single trajectory would not)
    n_finetune_traj=17,
)
ROBERTSON = dict(
    decade_start=-6.0, decade_end=2.0, step=0.05,
    n_pool_traj=40, n_val_traj=6, n_calib_traj=16, n_test_traj=10,
    ic_lo=5e-4, ic_hi=1e-2, shift_k1=[0.02, 0.08],
    group=None,
)
KS = dict(
    L=22.0, N=64, dt=1.0 / 64.0, stride=16, frame_dt=0.25,
    n_pool=5_000, pool_burn=500, n_val=500,
    n_calib_traj=12, n_test_traj=10, n_frames_traj=241, traj_burn=200,
    shift_L=[16.0, 32.0],
    group=KSFlip(),
)
PENDULUM = dict(
    dt=0.1, substeps=10,
    n_pool_traj=30, n_val_traj=6, n_calib_traj=16, n_test_traj=20,
    n_frames_pool=2_000, n_frames_traj=601, pool_burn=50,
    H_lo=0.05, H_hi=2.8,
    group=DiagonalReflection([-1.0, 1.0, -1.0]),
)

SEEDS = dict(
    lorenz_pool=11, lorenz_calib=12, lorenz_test=13, lorenz_shift=14,
    lorenz_finetune=15,
    rob_pool=21, rob_val=22, rob_calib=23, rob_test=24, rob_shift=25,
    ks_pool=31, ks_calib=32, ks_test=33, ks_shift=34,
    pen_pool=41, pen_val=42, pen_calib=43, pen_test=44,
)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _save(path, **arrays):
    np.savez_compressed(path, **arrays)
    return _sha256(path + ".npz" if not path.endswith(".npz") else path)


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #


def gen_lorenz(out_dir, cfg=LORENZ):
    os.makedirs(out_dir, exist_ok=True)
    rhs = lambda x: S.lorenz_rhs(x, cfg["sigma"], cfg["rho"], cfg["beta"])
    rng = np.random.default_rng(SEEDS["lorenz_pool"])

    # long pool trajectory (burn-in first)
    x = rng.normal(0.0, 8.0, size=3)
    x[2] += 27.8
    burn = S.rk4_trajectory(rhs, x[None, :], cfg["pool_burn"], cfg["dt"],
                            cfg["substeps"])
    pool = S.rk4_trajectory(rhs, burn[-1, :1], cfg["n_pool"], cfg["dt"],
                            cfg["substeps"])[:, 0, :]
    n_val = cfg["n_val"]
    train_region = pool[:len(pool) - n_val]
    mu, sd = symmetry_aware_stats(train_region, cfg["group"])
    files = {"pool": _save(os.path.join(out_dir, "pool"),
                           states=pool)}

    # calibration / test trajectories (batched, fresh ICs + burn-in)
    def traj_set(seed, n_traj, rho=None):
        r = np.random.default_rng(seed)
        x0 = r.normal(0.0, 8.0, size=(n_traj, 3))
        x0[:, 2] += 27.8
        f = lambda z: S.lorenz_rhs(z, cfg["sigma"], rho or cfg["rho"],
                                   cfg["beta"])
        burntr = S.rk4_trajectory(f, x0, cfg["traj_burn"], cfg["dt"],
                                  cfg["substeps"])
        return S.rk4_trajectory(f, burntr[-1], cfg["n_frames_traj"],
                                cfg["dt"], cfg["substeps"])

    files["calib"] = _save(os.path.join(out_dir, "calib"),
                           traj=traj_set(SEEDS["lorenz_calib"],
                                         cfg["n_calib_traj"]))
    files["test"] = _save(os.path.join(out_dir, "test"),
                          traj=traj_set(SEEDS["lorenz_test"],
                                        cfg["n_test_traj"]))
    for rho in cfg["shift_rhos"]:
        files[f"test_rho{rho}"] = _save(
            os.path.join(out_dir, f"test_rho{rho}"),
            traj=traj_set(SEEDS["lorenz_shift"] + int(rho * 10),
                          cfg["n_test_traj"], rho=rho))
    # fine-tune set at rho = 35 (17 trajectories for the E5 recovery arm:
    # traj 0 = fine-tuning pairs source, trajs 1-16 = held-out shifted
    # calibration trajectories; the first trajectory is identical to the
    # originally released single-trajectory set - same seed and IC stream)
    ft = traj_set(SEEDS["lorenz_finetune"], cfg["n_finetune_traj"], rho=35.0)
    files["finetune_rho35"] = _save(os.path.join(out_dir, "finetune_rho35"),
                                    traj=ft)
    lam = S.lorenz_lyapunov(cfg["sigma"], cfg["rho"], cfg["beta"],
                            dt=0.01, n_steps=40_000, discard=4_000)
    meta = dict(system="lorenz", dt=cfg["dt"], dim=3,
                sys_sigma=cfg["sigma"], sys_rho=cfg["rho"], sys_beta=cfg["beta"],
                n_pool=len(pool), n_val=n_val,
                n_calib_traj=cfg["n_calib_traj"], n_test_traj=cfg["n_test_traj"],
                n_frames_traj=cfg["n_frames_traj"], substeps=cfg["substeps"],
                n_finetune_traj=cfg["n_finetune_traj"],
                pool_integrator=f"RK4, dt_int = dt/{cfg['substeps']}",
                shift_rhos=cfg["shift_rhos"],
                mu=mu.tolist(), sigma=sd.tolist(),
                train_var=(train_region.var(axis=0)).tolist(),
                lyapunov_max=lam, seeds={k: v for k, v in SEEDS.items()
                                         if "lorenz" in k},
                files=files)
    return meta


def gen_robertson(out_dir, cfg=ROBERTSON):
    os.makedirs(out_dir, exist_ok=True)
    t_grid, taus = S.robertson_log_grid(cfg["decade_start"],
                                        cfg["decade_end"], cfg["step"])

    def traj_set(seed, n_traj, k1=0.04):
        r = np.random.default_rng(seed)
        a = r.uniform(cfg["ic_lo"], cfg["ic_hi"], n_traj)
        b = r.uniform(cfg["ic_lo"], cfg["ic_hi"], n_traj)
        out = np.empty((len(t_grid), n_traj, 3))
        for i in range(n_traj):
            y0 = np.array([1.0 - a[i] - b[i], a[i], b[i]])
            out[:, i, :] = S.robertson_reference(y0, t_grid, k1=k1)
        return out

    pool = traj_set(SEEDS["rob_pool"], cfg["n_pool_traj"])
    val = traj_set(SEEDS["rob_val"], cfg["n_val_traj"])
    calib = traj_set(SEEDS["rob_calib"], cfg["n_calib_traj"])
    test = traj_set(SEEDS["rob_test"], cfg["n_test_traj"])
    X = pool[:-1].reshape(-1, 3)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-12
    files = {
        "pool": _save(os.path.join(out_dir, "pool"), traj=pool),
        "val": _save(os.path.join(out_dir, "val"), traj=val),
        "calib": _save(os.path.join(out_dir, "calib"), traj=calib),
        "test": _save(os.path.join(out_dir, "test"), traj=test),
    }
    for k1 in cfg["shift_k1"]:
        files[f"test_k1_{k1}"] = _save(
            os.path.join(out_dir, f"test_k1_{k1}"),
            traj=traj_set(SEEDS["rob_shift"] + int(k1 * 500), cfg["n_test_traj"],
                          k1=k1))
    meta = dict(system="robertson", dim=3, n_pool_traj=cfg["n_pool_traj"],
                n_frames=len(t_grid), frame_step_log10=cfg["step"],
                t_grid=t_grid.tolist(), taus=taus.tolist(),
                k=[0.04, 3.0e7, 1.0e4], shift_k1=cfg["shift_k1"],
                mu=mu.tolist(), sigma=sd.tolist(),
                train_var=X.var(axis=0).tolist(),
                seeds={k: v for k, v in SEEDS.items() if "rob" in k},
                files=files)
    return meta


def gen_ks(out_dir, cfg=KS):
    os.makedirs(out_dir, exist_ok=True)
    sim = S.KSReference(cfg["L"], cfg["N"], cfg["dt"])
    rng = np.random.default_rng(SEEDS["ks_pool"])
    u0 = S.ks_initial_condition(rng, cfg["L"], cfg["N"])
    burn = sim.run(u0, cfg["pool_burn"], stride=cfg["stride"])
    pool = sim.run(burn[-1], cfg["n_pool"], stride=cfg["stride"])
    n_val = cfg["n_val"]
    train_region = pool[:len(pool) - n_val]
    mu, sd = symmetry_aware_stats(train_region, cfg["group"])

    def traj_set(seed, n_traj, L=None):
        sim_i = sim if L is None else S.KSReference(L, cfg["N"], cfg["dt"])
        r = np.random.default_rng(seed)
        outs = []
        for i in range(n_traj):
            u = S.ks_initial_condition(r, L or cfg["L"], cfg["N"])
            b = sim_i.run(u, cfg["traj_burn"], stride=cfg["stride"])
            outs.append(sim_i.run(b[-1], cfg["n_frames_traj"],
                                  stride=cfg["stride"]))
        return np.stack(outs, axis=1)  # (T, n_traj, N)

    files = {"pool": _save(os.path.join(out_dir, "pool"), states=pool)}
    files["calib"] = _save(os.path.join(out_dir, "calib"),
                           traj=traj_set(SEEDS["ks_calib"], cfg["n_calib_traj"]))
    files["test"] = _save(os.path.join(out_dir, "test"),
                          traj=traj_set(SEEDS["ks_test"], cfg["n_test_traj"]))
    for L in cfg["shift_L"]:
        files[f"test_L{L}"] = _save(
            os.path.join(out_dir, f"test_L{L}"),
            traj=traj_set(SEEDS["ks_shift"] + int(L), cfg["n_test_traj"], L=L))
    meta = dict(system="ks", dim=cfg["N"], L=cfg["L"], N=cfg["N"],
                dt_int=cfg["dt"], stride=cfg["stride"], frame_dt=cfg["frame_dt"],
                n_pool=len(pool), n_val=n_val,
                n_calib_traj=cfg["n_calib_traj"], n_test_traj=cfg["n_test_traj"],
                n_frames_traj=cfg["n_frames_traj"],
                integrator="IF-RK4 (integrating factor, 4th order)",
                shift_L=cfg["shift_L"],
                mu=mu.tolist(), sigma=sd.tolist(),
                train_var=(train_region.var(axis=0)).tolist(),
                mean_energy=float(np.mean(S.KSReference.energy(pool))),
                seeds={k: v for k, v in SEEDS.items() if "ks" in k},
                files=files)
    return meta


def gen_pendulum(out_dir, cfg=PENDULUM):
    os.makedirs(out_dir, exist_ok=True)

    def ics(rng, n):
        # (s, c, p) states sampled from mixed libration/rotation energies
        q0 = rng.uniform(-np.pi, np.pi, n)
        H = rng.uniform(cfg["H_lo"], cfg["H_hi"], n)
        p0 = rng.choice([-1.0, 1.0], n) * np.sqrt(
            np.maximum(2.0 * (H - (1.0 - np.cos(q0))), 1e-6))
        return np.stack([np.sin(q0), np.cos(q0), p0], axis=-1)

    # RK4 reference in periodic coordinates (non-chaotic: errors do not
    # amplify) with the analytic pendulum_hamiltonian_sc as diagnostic
    integrate = lambda x, n, dt, sub: S.rk4_trajectory(
        S.pendulum_sc_rhs, x, n, dt, sub)

    rng = np.random.default_rng(SEEDS["pen_pool"])
    x0 = ics(rng, cfg["n_pool_traj"])
    burn = integrate(x0, cfg["pool_burn"], cfg["dt"], cfg["substeps"])
    pool = integrate(burn[-1], cfg["n_frames_pool"], cfg["dt"],
                     cfg["substeps"])  # (T, n_traj, 3)
    X = pool[:-1].reshape(-1, 3)
    mu, sd = symmetry_aware_stats(X, cfg["group"])

    def traj_set(seed, n_traj, n_frames):
        r = np.random.default_rng(seed)
        x = ics(r, n_traj)
        b = integrate(x, cfg["pool_burn"], cfg["dt"], cfg["substeps"])
        return integrate(b[-1], n_frames, cfg["dt"], cfg["substeps"])

    files = {
        "pool": _save(os.path.join(out_dir, "pool"), traj=pool),
        "val": _save(os.path.join(out_dir, "val"),
                     traj=traj_set(SEEDS["pen_val"], cfg["n_val_traj"],
                                   cfg["n_frames_pool"])),
        "calib": _save(os.path.join(out_dir, "calib"),
                       traj=traj_set(SEEDS["pen_calib"], cfg["n_calib_traj"],
                                     cfg["n_frames_traj"])),
        "test": _save(os.path.join(out_dir, "test"),
                      traj=traj_set(SEEDS["pen_test"], cfg["n_test_traj"],
                                    cfg["n_frames_traj"])),
    }
    meta = dict(system="pendulum", dt=cfg["dt"], dim=3,
                coordinates="(sin q, cos q, p)",
                n_pool_traj=cfg["n_pool_traj"], n_frames_pool=cfg["n_frames_pool"],
                n_calib_traj=cfg["n_calib_traj"], n_test_traj=cfg["n_test_traj"],
                n_frames_traj=cfg["n_frames_traj"], substeps=cfg["substeps"],
                pool_integrator="RK4 dt=dt/10 (non-chaotic system)",
                H_range=[cfg["H_lo"], cfg["H_hi"]],
                mu=mu.tolist(), sigma=sd.tolist(),
                train_var=X.var(axis=0).tolist(),
                seeds={k: v for k, v in SEEDS.items() if "pen" in k},
                files=files)
    return meta


# --------------------------------------------------------------------------- #
# Card and loading
# --------------------------------------------------------------------------- #


def write_data_card(data_dir=DATA_DIR):
    lines = [
        "# Data card",
        "",
        "All datasets are generated deterministically by",
        "`python -m src.data` from the seeds recorded in `src/data.py`.",
        "The splits follow the anti-leakage protocol: the training pool,",
        "the calibration trajectories, and the test trajectories are",
        "generated from independent seeds; the validation split is the",
        "contiguous tail of the pool (time-ordered); normalisation",
        "statistics are computed on the training region only.",
        "",
        "| system | frames pool | train pairs | calib / test |",
        "|---|---|---|---|",
    ]
    rows = {
        "lorenz": "10 000 (t = 1000) | up to 8 000 | 24 / 20 x 1001 frames",
        "robertson": "40 traj x 161 log-frames | 6 240 | 16 / 10 x 161",
        "ks": "5 000 (t = 1250) | up to 4 096 | 12 / 10 x 241 frames",
        "pendulum": "30 traj x 2 000 | up to 8 192 | 16 / 20 x 601 frames",
    }
    for k, v in rows.items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## SHA-256 checksums", ""]
    for sysname in ["lorenz", "robertson", "ks", "pendulum"]:
        meta_path = os.path.join(data_dir, sysname, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            lines.append(f"### {sysname}")
            for key, digest in meta["files"].items():
                lines.append(f"- {key}: {digest}")
            lines.append("")
    with open(os.path.join(data_dir, "DATACARD.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def generate_all(data_dir=DATA_DIR):
    os.makedirs(data_dir, exist_ok=True)
    metas = {}
    gens = {"lorenz": gen_lorenz, "robertson": gen_robertson,
            "ks": gen_ks, "pendulum": gen_pendulum}
    for name, gen in gens.items():
        meta_path = os.path.join(data_dir, name, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                metas[name] = json.load(f)
            print(f"{name}: already generated, skipping")
            continue
        print(f"{name}: generating ...")
        metas[name] = gen(os.path.join(data_dir, name))
        with open(meta_path, "w") as f:
            json.dump(metas[name], f, indent=2)
        print(f"{name}: done")
    write_data_card(data_dir)
    return metas


def load_system(name, data_dir=DATA_DIR):
    with open(os.path.join(data_dir, name, "meta.json")) as f:
        meta = json.load(f)
    d = os.path.join(data_dir, name)
    out = {"meta": meta}
    for key in os.listdir(d):
        if key.endswith(".npz"):
            out[key[:-4]] = np.load(os.path.join(d, key))
    return out


if __name__ == "__main__":
    metas = generate_all()
    for k, m in metas.items():
        print(k, "ok:", sorted(m["files"].keys()))
    print("data card written")
