"""Fast correctness tests (< 2 min). Run: python -m tests.test_all

These verify the load-bearing claims of the implementation:
  1. Reference integrators match scipy at tight tolerance.
  2. The KS discretisation respects its Z2 symmetry exactly and is
     time-step converged.
  3. Equivariant flow maps commute with the group action to float
     precision.
  4. The conservation projection conserves mass exactly.
  5. Split-conformal intervals achieve their nominal coverage on
     exchangeable data.
  6. Metrics and baselines behave as specified.
"""

import numpy as np
import torch

from src import systems as S
from src.conformal import (calibrate_one_step, conformal_quantile,
                           one_step_interval)
from src.metrics import nmse_curve, vpt_from_curve
from src.models import ConservationFlowMap, FlowMap
from src.symmetries import DiagonalReflection, KSFlip, Negation


def test_lorenz_reference():
    """Reference accuracy on the attractor: chaotic amplification makes
    long pointwise comparison meaningless, so we check the local (per-frame)
    accuracy and a short window with bounded amplification."""
    from scipy.integrate import solve_ivp
    rng = np.random.default_rng(0)
    x = rng.normal(0, 8, 3)
    x[2] += 27.8
    burn = S.rk4_trajectory(S.lorenz_rhs, x[None], 200, 0.1, 50)
    x0 = burn[-1, 0]  # on-attractor start
    ref = solve_ivp(lambda t, y: S.lorenz_rhs(y), (0, 1.0), x0,
                    rtol=1e-13, atol=1e-13,
                    t_eval=np.arange(0.1, 1.01, 0.1), method="DOP853").y.T
    traj = S.rk4_trajectory(S.lorenz_rhs, x0[None], 10, 0.1, 50)[:, 0, :]
    e0 = np.max(np.abs(traj[0] - ref[0]))
    emax = np.max(np.abs(traj - ref))
    assert e0 < 2e-7, f"per-frame reference error too large: {e0}"
    assert emax < 1e-3, f"short-window reference error too large: {emax}"
    print(f"  lorenz RK4 (dt=0.002) vs DOP853 rtol=1e-13: frame error "
          f"{e0:.1e}, 10-frame window {emax:.1e}  OK")


def test_robertson_reference():
    t, _ = S.robertson_log_grid()
    y0 = np.array([1.0, 0.0, 0.0])
    a = S.robertson_reference(y0, t)
    b = S.robertson_reference(y0, t, k1=0.04)  # same params
    assert np.allclose(a, b)
    sol = S.robertson_reference(y0, t)
    # tighter-tolerance rerun through the public API with scipy defaults
    from scipy.integrate import solve_ivp
    sol2 = solve_ivp(lambda tt, y: S.robertson_rhs(y), (t[0], t[-1]), y0,
                     method="BDF", rtol=1e-12, atol=[1e-16, 1e-20, 1e-16],
                     dense_output=True).sol(t).T
    # scale-aware: relative to each component's maximum over the grid
    rel = max(np.max(np.abs(sol[:, j] - sol2[:, j])) / np.max(np.abs(sol2[:, j]))
              for j in range(3))
    assert rel < 1e-5, f"robertson reference not converged: {rel}"
    print(f"  robertson BDF rtol=1e-10 vs 1e-12: max rel diff {rel:.1e}  OK")


def test_ks_symmetry_and_convergence():
    sim = S.KSReference(22.0, 64, 1.0 / 64.0)
    rng = np.random.default_rng(0)
    u0 = S.ks_initial_condition(rng, 22.0, 64)
    flip = KSFlip()
    u1 = sim.run(u0, 40, stride=4)          # t = 40*4*dt = 2.5
    v1 = sim.run(flip.apply(u0[None, :], 1)[0], 40, stride=4)
    sym_err = np.max(np.abs(flip.apply(u1, 1) - v1))
    assert sym_err < 1e-10, f"KS discretisation not equivariant: {sym_err}"
    print(f"  KS Z2 symmetry of discretisation: max residual = {sym_err:.2e}"
          "  OK")
    # step-size convergence (halving dt at fixed final time)
    sim_h = S.KSReference(22.0, 64, 1.0 / 128.0)
    a = sim.run(u0, 10, stride=8)           # t = 1.25
    b = sim_h.run(u0, 10, stride=16)        # same t
    diff = np.max(np.abs(a - b))
    rel = diff / np.max(np.abs(a))
    assert rel < 5e-3, f"KS not step-converged: rel diff {rel}"
    print(f"  KS dt-halving relative difference: {rel:.2e}  OK")
    # energy boundedness on the attractor
    long = sim.run(u0, 400, stride=16)
    E = S.KSReference.energy(long)
    assert np.all(np.isfinite(E)) and E.max() < 20.0
    print(f"  KS energy over t=100: max {E.max():.2f}, mean {E.mean():.2f}"
          "  bounded  OK")


def test_flowmap_equivariance():
    torch.manual_seed(0)
    for group in [DiagonalReflection([-1.0, -1.0, 1.0]), Negation()]:
        mu = np.zeros(3) if isinstance(group, Negation) else np.array(
            [0.0, 0.0, 27.8])
        sd = np.array([8.4, 8.4, 7.9]) if isinstance(group, Negation) \
            else np.array([8.4, 8.4, 7.9])
        net = FlowMap(mu, sd, group=group, core="mlp",
                      core_kwargs=dict(hidden=32, depth=2))
        x = np.random.default_rng(1).normal(size=(64, 3)) * np.array(sd) + mu
        with torch.no_grad():
            Fx = net(torch.as_tensor(x, dtype=torch.float32)).numpy()
            Fgx = net(torch.as_tensor(group.apply(x, 1),
                                      dtype=torch.float32)).numpy()
        gFx = group.apply(Fx, 1)
        err = np.max(np.abs(Fgx - gFx)) / (np.max(np.abs(Fx)) + 1e-9)
        assert err < 1e-5, f"equivariance violated: {err}"
        print(f"  FlowMap equivariance ({type(group).__name__}): "
              f"rel err {err:.1e}  OK")
    # KS flip wrapper on a conv core
    netk = FlowMap(np.zeros(64), np.full(64, 2.0), group=KSFlip(),
                   core="conv", core_kwargs=dict(channels=8, depth=2,
                                                 kernel=9))
    u = np.random.default_rng(2).normal(size=(4, 64))
    with torch.no_grad():
        Fu = netk(torch.as_tensor(u, dtype=torch.float32)).numpy()
        Fgu = netk(torch.as_tensor(KSFlip().apply(u, 1),
                                   dtype=torch.float32)).numpy()
    gFu = KSFlip().apply(Fu, 1)
    err = np.max(np.abs(Fgu - gFu)) / (np.max(np.abs(Fu)) + 1e-9)
    assert err < 1e-5, f"KS conv equivariance violated: {err}"
    print(f"  FlowMap equivariance (KSFlip conv): rel err {err:.1e}  OK")


def test_conservation():
    torch.manual_seed(3)
    net = ConservationFlowMap(np.zeros(3), np.ones(3),
                              core_kwargs=dict(hidden=32, depth=2))
    x = np.array([[1.0, 0.0, 0.0]])
    xt = torch.as_tensor(x, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(200):
            xt = net(xt)
    s = xt.numpy().sum(axis=1)
    assert np.all(np.abs(s - 1.0) < 1e-5), f"conservation broken: {s}"
    print(f"  conservation projection after 200 steps: |sum - 1| = "
          f"{np.max(np.abs(s - 1.0)):.1e}  OK")


def test_conformal_coverage():
    rng = np.random.default_rng(4)
    n = 400
    x = rng.normal(size=(n, 1))
    y = 2.0 * x + rng.normal(size=(n, 1)) * 0.5
    mu = 2.0 * x
    sd = np.full_like(y, 0.3)  # deliberately mis-scaled spread
    q = calibrate_one_step(mu[:300], sd[:300], y[:300], alpha=0.10)
    lo, hi = one_step_interval(mu[300:], sd[300:], q)
    cov = np.mean((y[300:] >= lo) & (y[300:] <= hi))
    assert 0.86 <= cov <= 0.97, f"coverage {cov}"
    # exact quantile definition
    s = np.arange(1, 11) / 10.0
    assert conformal_quantile(s, 0.1) == 1.0
    print(f"  conformal coverage with mis-scaled spread: {cov:.3f}"
          " (nominal 0.90)  OK")


def test_metrics_and_flip():
    curve = np.concatenate([np.zeros(50), 5.0 * np.ones(50)])
    # crosses 1.0 between frame 49 (0.0) and frame 50 (5.0): t = (49+0.2)*0.1
    assert abs(vpt_from_curve(curve, 0.1, 1.0) - 4.92) < 1e-9
    f = KSFlip()
    u = np.random.default_rng(5).normal(size=(3, 64))
    assert np.allclose(f.apply(f.apply(u, 1), 1), u)
    print("  VPT interpolation and KSFlip involution  OK")


def test_verlet_energy():
    x0 = np.array([[1.0, 0.5], [2.0, -1.0]])
    traj = S.verlet_trajectory(x0, 2000, 0.1, 10)
    H = S.pendulum_hamiltonian(traj)
    drift = np.max(np.abs(H - H[0]))
    assert drift < 1e-3, f"Verlet energy drift {drift}"
    print(f"  Verlet energy drift over t=200: {drift:.1e}  OK")


if __name__ == "__main__":
    test_lorenz_reference()
    test_robertson_reference()
    test_ks_symmetry_and_convergence()
    test_flowmap_equivariance()
    test_conservation()
    test_conformal_coverage()
    test_metrics_and_flip()
    test_verlet_energy()
    print("ALL TESTS PASSED")
