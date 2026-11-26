"""Classical and strong machine-learning baselines.

* Persistence: x_{t+1} = x_t (no-skill reference).
* DMD / linear autoregression: least-squares affine map on (normalised)
  states - the classical data-driven baseline.
* Echo-state network (reservoir computing): the strongest published
  data-driven baseline for chaotic prediction (Lorenz, KS). The reservoir
  state is carried per trajectory; training is teacher-forced on the
  training sequences (the same frames the network methods see, in their
  natural temporal order), with a washout that is excluded from the
  readout fit. Hyper-parameters are grid-searched on validation rollouts
  only (experiments/exp0_tuning.py).

Reservoir initialisation for test rollouts: when a continuation
warm-up prefix is available (Lorenz, KS) the reservoir is driven with the
observed prefix of the very trajectory being forecast (no future
information); for initial-condition-only forecasts (Robertson, pendulum)
the reservoir is settled on each forecast origin with a constant-input
washout.  No test information beyond the forecast origin x0 itself is
used in either case.
"""

from __future__ import annotations

import numpy as np


class PersistenceModel:
    def __init__(self):
        pass

    def rollout(self, x0, n_frames):
        x = np.asarray(x0)[None, ...]
        return np.repeat(x, n_frames, axis=0)


class DMDModel:
    """Affine linear one-step map fitted by ridge least squares on
    normalised states."""

    def __init__(self, ridge=1e-6):
        self.ridge = ridge

    def fit(self, X, Y, mu, sigma):
        self.mu, self.sigma = np.asarray(mu), np.asarray(sigma)
        Zx = (X - self.mu) / self.sigma
        Zy = (Y - self.mu) / self.sigma
        d = X.shape[1]
        A = np.hstack([Zx, np.ones((len(Zx), 1))])
        reg = self.ridge * np.eye(d + 1)
        reg[-1, -1] = 0.0
        self.W = np.linalg.solve(A.T @ A + reg, A.T @ Zy)
        return self

    def step(self, x):
        z = (x - self.mu) / self.sigma
        zn = np.hstack([z, np.ones((len(z), 1))]) @ self.W
        return zn * self.sigma + self.mu

    def rollout(self, x0, n_frames):
        x = np.asarray(x0).copy()
        out = np.empty((n_frames,) + x.shape)
        for t in range(n_frames):
            x = self.step(x)
            out[t] = x
        return out


class EchoStateNetwork:
    """Leaky-integrator echo-state network with ridge readout.

    h_t = (1-a) h_{t-1} + a tanh([1; u_t] W_in^T + h_{t-1} W^T)
    readout: u_{t+1} = [1; u_t; h_t] W_out   (teacher forcing in training)
    rollout: the predicted u_{t+1} is fed back into the reservoir.
    The reservoir state is a (n_seq, N) matrix: one state per sequence.
    """

    def __init__(self, n_reservoir=800, spectral_radius=0.9, leak=1.0,
                 input_scale=0.5, ridge=1e-6, seed=0, connectivity=6):
        self.p = dict(n_reservoir=n_reservoir, spectral_radius=spectral_radius,
                      leak=leak, input_scale=input_scale, ridge=ridge,
                      seed=seed, connectivity=connectivity)

    def _init_weights(self, d, rng):
        p = self.p
        N = p["n_reservoir"]
        W_in = rng.uniform(-p["input_scale"], p["input_scale"],
                           size=(d + 1, N))
        W = np.zeros((N, N))
        n_conn = N * p["connectivity"]
        rows = rng.integers(0, N, size=n_conn)
        cols = rng.integers(0, N, size=n_conn)
        vals = rng.uniform(-1, 1, size=n_conn)
        W[rows, cols] = vals
        eig = np.max(np.abs(np.linalg.eigvals(W)))
        if eig > 0:
            W = W * (p["spectral_radius"] / eig)
        return W_in, W

    def _run_states(self, Z, h):
        """Advance reservoir over normalised sequences Z (T, n, d) from
        state h (n, N); returns H (T, n, N)."""
        p = self.p
        T, n, d = Z.shape
        a = p["leak"]
        one = np.ones((n, 1))
        H = np.empty((T, n, p["n_reservoir"]))
        for t in range(T):
            uext = np.hstack([one, Z[t]])              # (n, d+1)
            h = (1 - a) * h + a * np.tanh(uext @ self.W_in + h @ self.W.T)
            H[t] = h
        return H, h

    def fit_sequences(self, U, mu, sigma, washout=200):
        """Teacher-forced fit on frame sequences U (T, n, d)."""
        p = self.p
        self.mu, self.sigma = np.asarray(mu), np.asarray(sigma)
        rng = np.random.default_rng(p["seed"])
        Z = (np.asarray(U, dtype=float) - self.mu) / self.sigma
        T, n, d = Z.shape
        self.W_in, self.W = self._init_weights(d, rng)
        h0 = np.zeros((n, p["n_reservoir"]))
        H, _ = self._run_states(Z, h0)
        w = min(washout, max(0, T - 2))
        # inputs Z[t], reservoir H[t], targets Z[t+1]; flatten (T-1-w, n)
        n_rows = (T - 1 - w) * n
        A = np.hstack([np.ones((n_rows, 1)), Z[w:T - 1].reshape(-1, d),
                       H[w:T - 1].reshape(-1, p["n_reservoir"])])
        B = Z[w + 1:T].reshape(-1, d)
        reg = p["ridge"] * np.eye(A.shape[1])
        self.W_out = np.linalg.solve(A.T @ A + reg, A.T @ B)
        return self

    def warm_state(self, U_warm, n_copy):
        """Reservoir state after running the warm-up sequence(s); the final
        state of the last sequence is replicated n_copy times (used to
        initialise test rollouts)."""
        Z = (np.asarray(U_warm, dtype=float) - self.mu) / self.sigma
        if Z.ndim == 2:
            Z = Z[:, None, :]                       # (T, 1, d)
        _, h = self._run_states(Z, np.zeros((Z.shape[1], self.p["n_reservoir"])))
        return np.tile(h[-1], (n_copy, 1))

    def rollout(self, x0, n_frames, h0=None):
        """Autonomous rollout from states x0 (n, d); h0 (n, N) optional."""
        p = self.p
        x = np.asarray(x0, dtype=float)
        n, d = x.shape
        h = h0 if h0 is not None else np.zeros((n, p["n_reservoir"]))
        u = (x - self.mu) / self.sigma
        out = np.empty((n_frames, n, d))
        one = np.ones((n, 1))
        a = p["leak"]
        for t in range(n_frames):
            uext = np.hstack([one, u])
            h = (1 - a) * h + a * np.tanh(uext @ self.W_in + h @ self.W.T)
            z = np.hstack([one, u, h])
            u = z @ self.W_out
            out[t] = u * self.sigma + self.mu
        return out
