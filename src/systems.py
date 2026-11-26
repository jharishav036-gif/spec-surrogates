"""Reference systems and ground-truth integrators for the SPEC surrogate study.

Every system exposes:
  * an analytic right-hand side (vector field) where available,
  * a reference integrator producing frames on a uniform time grid (the
    ground truth the surrogates must reproduce),
  * problem-specific diagnostics (energy, invariants, Lyapunov exponent).

All integrators are deterministic given the seeds supplied by the caller.
The KS reference is a fourth-order integrating-factor Runge-Kutta scheme
(IF-RK4, Lawson-type) which integrates the stiff linear part of the
Fourier-Galerkin KS system exactly; the scheme is overflow-free because
only decaying exponentials of the linear operator ever materialise.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

# --------------------------------------------------------------------------- #
# Lorenz-63 family
# --------------------------------------------------------------------------- #


def lorenz_rhs(x, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    """Lorenz-63 vector field; x has shape (..., 3).

    dx = sigma (y - x);  dy = x (rho - z) - y;  dz = x y - beta z.
    Equivariant under R = diag(-1, -1, +1): f(R x) = R f(x).
    """
    x_ = np.asarray(x, dtype=float)
    out = np.empty_like(x_)
    out[..., 0] = sigma * (x_[..., 1] - x_[..., 0])
    out[..., 1] = x_[..., 0] * (rho - x_[..., 2]) - x_[..., 1]
    out[..., 2] = x_[..., 0] * x_[..., 1] - beta * x_[..., 2]
    return out


def rk4_step(rhs, x, dt):
    k1 = rhs(x)
    k2 = rhs(x + 0.5 * dt * k1)
    k3 = rhs(x + 0.5 * dt * k2)
    k4 = rhs(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4_trajectory(rhs, x0, n_frames, dt_frame, substeps=10):
    """Batch RK4 integration; x0 (n_traj, d) -> (n_frames, n_traj, d).

    The internal step is dt_frame / substeps. Frames are recorded after each
    frame stride, so frame k is the state at time k * dt_frame.
    """
    h = dt_frame / substeps
    x = np.asarray(x0, dtype=float).copy()
    out = np.empty((n_frames, x.shape[0], x.shape[1]))
    for i in range(n_frames):
        for _ in range(substeps):
            x = rk4_step(rhs, x, h)
        out[i] = x
    return out


def lorenz_lyapunov(sigma=10.0, rho=28.0, beta=8.0 / 3.0,
                    dt=0.01, n_steps=60_000, discard=5_000):
    """Largest Lyapunov exponent via Benettin's two-trajectory algorithm."""
    rhs = lambda z: lorenz_rhs(z, sigma, rho, beta)
    x1 = np.array([1.0, 1.0, 20.0])
    x2 = x1 + np.array([1e-8, 0.0, 0.0])
    d0 = np.linalg.norm(x2 - x1)
    total, count = 0.0, 0
    for i in range(n_steps):
        x1 = rk4_step(rhs, x1, dt)
        x2 = rk4_step(rhs, x2, dt)
        d = max(np.linalg.norm(x2 - x1), 1e-300)
        if i >= discard:
            total += np.log(d / d0)
            count += 1
        x2 = x1 + (d0 / d) * (x2 - x1)
    return total / (count * dt)


# --------------------------------------------------------------------------- #
# Robertson stiff kinetics
# --------------------------------------------------------------------------- #


def robertson_rhs(y, k1=0.04, k2=3.0e7, k3=1.0e4):
    y_ = np.asarray(y, dtype=float)
    out = np.empty_like(y_)
    out[..., 0] = -k1 * y_[..., 0] + k2 * y_[..., 1] * y_[..., 2]
    out[..., 1] = k1 * y_[..., 0] - k2 * y_[..., 1] * y_[..., 2] \
        - k3 * y_[..., 1] ** 2
    out[..., 2] = k3 * y_[..., 1] ** 2
    return out


def robertson_reference(y0, t_grid, k1=0.04, k2=3.0e7, k3=1.0e4):
    """BDF reference solution with dense output, evaluated on t_grid.

    Returns (len(t_grid), 3). rtol/atol chosen so the solution is converged
    to well below the surrogate error scale (verified in tests).
    """
    sol = solve_ivp(
        lambda t, y: robertson_rhs(y, k1, k2, k3),
        (t_grid[0], t_grid[-1]), np.asarray(y0, dtype=float),
        method="BDF", rtol=1e-10, atol=[1e-14, 1e-18, 1e-14],
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.sol(t_grid).T  # (n_frames, 3)


def robertson_log_grid(decade_start=-6.0, decade_end=2.0, step=0.05):
    """Uniform-in-log10(time) frame grid: 10**tau for tau in the range."""
    taus = np.arange(decade_start, decade_end + 1e-9, step)
    return np.power(10.0, taus), taus


# --------------------------------------------------------------------------- #
# Kuramoto-Sivashinsky (1D, periodic) - IF-RK4 Fourier reference
# --------------------------------------------------------------------------- #


class KSReference:
    """Pseudo-spectral KS integrator, u_t = -u u_x - u_xx - u_xxxx.

    Domain [0, L) with N grid points. The linear operator L = k^2 - k^4 is
    integrated exactly (integrating factor); the nonlinear term is advanced
    with classical RK4 in the transformed variable. Only decaying
    exponentials e^{hL}, e^{hL/2} appear, so the scheme is overflow-free.
    """

    def __init__(self, L=22.0, N=64, dt=1.0 / 64.0):
        self.L, self.N, self.dt = float(L), int(N), float(dt)
        k = 2.0 * np.pi * np.fft.fftfreq(N, d=L / N)
        self.k = k
        self.lin = k ** 2 - k ** 4
        self._Eh = np.exp(self.dt * self.lin)
        self._Eh2 = np.exp(0.5 * self.dt * self.lin)

    def _nonlin(self, uhat):
        u = np.fft.ifft(uhat)
        nu = -(0.5j) * self.k * np.fft.fft(u ** 2)
        return nu

    def step(self, u):
        """One IF-RK4 step on physical-space state u (N,)."""
        h = self.dt
        uhat = np.fft.fft(u)
        k1 = self._nonlin(uhat)
        k2 = self._nonlin(self._Eh2 * (uhat + 0.5 * h * k1))
        k3 = self._nonlin(self._Eh2 * uhat + 0.5 * h * k2)
        k4 = self._nonlin(self._Eh * uhat + h * self._Eh2 * k3)
        uhat_new = self._Eh * uhat \
            + (h / 6.0) * (self._Eh * k1 + 2 * self._Eh2 * k2
                           + 2 * self._Eh2 * k3 + k4)
        return np.real(np.fft.ifft(uhat_new))

    def run(self, u0, n_frames, stride=16):
        """Return (n_frames, N): frames every `stride` internal steps."""
        u = np.asarray(u0, dtype=float).copy()
        out = np.empty((n_frames, self.N))
        for i in range(n_frames):
            for _ in range(stride):
                u = self.step(u)
            out[i] = u
        return out

    @staticmethod
    def energy(u):
        return 0.5 * np.mean(np.asarray(u) ** 2, axis=-1)


def ks_initial_condition(rng, L, N, n_modes=6, amplitude=1.0):
    """Band-limited random initial condition."""
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=L / N)
    uhat = np.zeros(N, dtype=complex)
    chosen = rng.choice(np.arange(1, min(n_modes + 1, N // 2)),
                        size=min(n_modes, N // 2 - 1), replace=False)
    for j in chosen:
        ph = rng.uniform(0, 2 * np.pi)
        uhat[j] = amplitude * np.exp(1j * ph)
        uhat[-j] = np.conj(uhat[j])
    return np.real(np.fft.ifft(uhat))


# --------------------------------------------------------------------------- #
# Pendulum (Hamiltonian)
# --------------------------------------------------------------------------- #


def pendulum_rhs(x):
    x_ = np.asarray(x, dtype=float)
    out = np.empty_like(x_)
    out[..., 0] = x_[..., 1]
    out[..., 1] = -np.sin(x_[..., 0])
    return out


def pendulum_sc_rhs(x):
    """Pendulum in periodic coordinates (s, c, p) = (sin q, cos q, p):
    ds = c p,  dc = -s p,  dp = -s.  Smooth and bounded everywhere."""
    x_ = np.asarray(x, dtype=float)
    out = np.empty_like(x_)
    out[..., 0] = x_[..., 1] * x_[..., 2]
    out[..., 1] = -x_[..., 0] * x_[..., 2]
    out[..., 2] = -x_[..., 0]
    return out


def pendulum_hamiltonian(x):
    """H for (q, p) input."""
    x_ = np.asarray(x, dtype=float)
    return 0.5 * x_[..., 1] ** 2 + (1.0 - np.cos(x_[..., 0]))


def pendulum_hamiltonian_sc(x):
    """H for (s, c, p) input: H = p^2/2 + 1 - c."""
    x_ = np.asarray(x, dtype=float)
    return 0.5 * x_[..., 2] ** 2 + (1.0 - x_[..., 1])


def sc_to_qp(x):
    """(s, c, p) -> (q, p) with q = atan2(s, c)."""
    x_ = np.asarray(x, dtype=float)
    return np.stack([np.arctan2(x_[..., 0], x_[..., 1]), x_[..., 2]],
                    axis=-1)


def qp_to_sc(x):
    """(q, p) -> (s, c, p)."""
    x_ = np.asarray(x, dtype=float)
    return np.stack([np.sin(x_[..., 0]), np.cos(x_[..., 0]), x_[..., 1]],
                    axis=-1)


def verlet_step(x, dt):
    """Stormer-Verlet for q' = p, p' = -sin(q)."""
    q, p = x[..., 0], x[..., 1]
    p_half = p - 0.5 * dt * np.sin(q)
    q_new = q + dt * p_half
    p_new = p_half - 0.5 * dt * np.sin(q_new)
    return np.stack([q_new, p_new], axis=-1)


def verlet_trajectory(x0, n_frames, dt_frame, substeps=10):
    h = dt_frame / substeps
    x = np.asarray(x0, dtype=float).copy()
    out = np.empty((n_frames,) + x.shape)
    for i in range(n_frames):
        for _ in range(substeps):
            x = verlet_step(x, h)
        out[i] = x
    return out
