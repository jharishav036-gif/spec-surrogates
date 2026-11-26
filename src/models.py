"""Surrogate architectures: normalised residual flow maps with optional
architectural equivariance (group averaging), a conservation projection for
the Robertson system, and deep ensembles.

The composite flow map is

    F(x) = A^-1( H( A(x) ) ),   A(x) = (x - mu) / sigma,

    H(z) = z + h(z)               (residual parameterisation, zero-init
                                   final layer of h)

with group averaging applied to H when a symmetry group is present:

    H_eq(z) = 0.5 * [ H(z) + g H(g z) ]

Because the normalisation statistics are chosen to commute with the group
action (symmetry-aware statistics), F is equivariant exactly, for any
parameter values of h. The conservation projection for Robertson acts on
the physical-space increment, P(v) = v - mean(v), which keeps
y1 + y2 + y3 constant to machine precision.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .symmetries import GroupAction


# --------------------------------------------------------------------------- #
# Cores
# --------------------------------------------------------------------------- #


class MLPCore(nn.Module):
    """Plain MLP core; the final linear layer is zero-initialised so that
    the flow map starts as the identity."""

    def __init__(self, dim, hidden=128, depth=3):
        super().__init__()
        layers = []
        d_in = dim
        for _ in range(depth):
            layers += [nn.Linear(d_in, hidden), nn.SiLU()]
            d_in = hidden
        last = nn.Linear(d_in, dim)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        layers += [last]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class ConvCore(nn.Module):
    """1D circular-convolution core for grid states (translation
    equivariant by weight sharing); zero-initialised final layer."""

    def __init__(self, n_grid, channels=32, depth=4, kernel=9):
        super().__init__()
        layers = []
        c_in = 1
        for _ in range(depth):
            layers += [nn.Conv1d(c_in, channels, kernel,
                                 padding=kernel // 2, padding_mode="circular"),
                       nn.SiLU()]
            c_in = channels
        last = nn.Conv1d(channels, 1, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        layers += [last]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        # z: (B, N) -> (B, 1, N) -> (B, N)
        return self.net(z.unsqueeze(1)).squeeze(1)


# --------------------------------------------------------------------------- #
# Composite flow map
# --------------------------------------------------------------------------- #


class FlowMap(nn.Module):
    """Normalised residual flow map with optional exact equivariance."""

    def __init__(self, mu, sigma, group: GroupAction | None = None,
                 core: str = "mlp", core_kwargs: dict | None = None):
        super().__init__()
        self.register_buffer("mu", torch.as_tensor(np.asarray(mu), dtype=torch.float32))
        self.register_buffer("sigma", torch.as_tensor(np.asarray(sigma), dtype=torch.float32))
        self.group = group
        core_kwargs = core_kwargs or {}
        if core == "mlp":
            self.core = MLPCore(len(mu), **core_kwargs)
        elif core == "conv":
            self.core = ConvCore(len(mu), **core_kwargs)
        else:
            raise ValueError(core)

    def _H(self, z):
        return z + self.core(z)

    def forward(self, x):
        z = (x - self.mu) / self.sigma
        if self.group is None:
            w = self._H(z)
        else:
            g = self.group
            gz = g.apply_torch(z, 1)
            w = 0.5 * (self._H(z) + g.apply_torch(self._H(gz), 1))
        return w * self.sigma + self.mu


class ConservationFlowMap(nn.Module):
    """Flow map with an exact linear-conservation projection.

    The increment F(x) - x is projected onto {v : sum_j v_j = 0} in physical
    coordinates, so sum_j F(x)_j = sum_j x_j exactly.
    """

    def __init__(self, mu, sigma, core: str = "mlp",
                 core_kwargs: dict | None = None):
        super().__init__()
        self.register_buffer("mu", torch.as_tensor(np.asarray(mu), dtype=torch.float32))
        self.register_buffer("sigma", torch.as_tensor(np.asarray(sigma), dtype=torch.float32))
        core_kwargs = core_kwargs or {}
        if core == "mlp":
            self.core = MLPCore(len(mu), **core_kwargs)
        else:
            raise ValueError("conservation map uses an MLP core")

    def forward(self, x):
        z = (x - self.mu) / self.sigma
        w = z + self.core(z)
        y = w * self.sigma + self.mu
        inc = y - x
        inc = inc - inc.mean(dim=-1, keepdim=True)
        return x + inc


# --------------------------------------------------------------------------- #
# Ensemble container and rollout utilities
# --------------------------------------------------------------------------- #


class FlowEnsemble:
    """A deep ensemble of flow maps with numpy input/output helpers."""

    def __init__(self, nets):
        self.nets = [n.eval() for n in nets]
        self.M = len(nets)

    @torch.no_grad()
    def predict(self, x, members: bool = False):
        """x: (B, d) numpy. Returns mean (B, d) and std (B, d) across
        members; with members=True returns (M, B, d)."""
        xt = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        outs = torch.stack([n(xt) for n in self.nets], dim=0)  # (M, B, d)
        if members:
            return outs.numpy()
        return outs.mean(0).numpy(), outs.std(0).numpy()

    @torch.no_grad()
    def rollout(self, x0, n_frames, member: int | None = None,
                z_clamp: float = 10.0):
        """x0: (B, d) numpy -> (T, B, d) for a single member, or
        (M, T, B, d) when member is None (all members).

        Predicted states are clipped to the +/- z_clamp sigma box of the
        training statistics in normalised coordinates.  The clip is
        inactive on-trajectory (attractor states stay within a few
        sigma); it only prevents unphysical runaway once a member has
        decorrelated, keeping ensemble degradation graceful.  It applies
        uniformly to every neural flow-map method (SPEC, MLP, aug).
        """
        x0 = np.asarray(x0, dtype=np.float64)
        if member is not None:
            net = self.nets[member]
            x = x0.copy()
            out = np.empty((n_frames,) + x.shape)
            xt = torch.as_tensor(x, dtype=torch.float32)
            lo = net.mu - z_clamp * net.sigma
            hi = net.mu + z_clamp * net.sigma
            for t in range(n_frames):
                xt = net(xt)
                xt = torch.minimum(torch.maximum(xt, lo), hi)
                out[t] = xt.numpy().astype(np.float64)
            return out
        outs = []
        for m in range(self.M):
            outs.append(self.rollout(x0, n_frames, member=m,
                                     z_clamp=z_clamp))
        return np.stack(outs, axis=0)  # (M, T, B, d)


@torch.no_grad()
def single_net_rollout(net, x0, n_frames):
    x = torch.as_tensor(np.asarray(x0), dtype=torch.float32)
    out = np.empty((n_frames,) + tuple(x.shape))
    for t in range(n_frames):
        x = net(x)
        out[t] = x.numpy().astype(np.float64)
    return out


def count_parameters(net) -> int:
    return sum(p.numel() for p in net.parameters())
