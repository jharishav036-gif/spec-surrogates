"""Group actions and architectural equivariance for the SPEC surrogates.

Symmetry groups used in this study
----------------------------------
Lorenz-63   Z2:  R = diag(-1,-1,+1), a rotation by pi about the z axis.
                 The vector field satisfies f(R x) = R f(x), hence the flow
                 map commutes with R.
Pendulum    Z2:  S = -I on (q, p). The flow map commutes with S.
KS          Z2:  (Su)(x) = -u(-x)  (reflection in space combined with sign
                 flip), a discrete symmetry of u_t = -u u_x - u_xx - u_xxxx.
                 Translation equivariance is handled by circular convolution.
Robertson   trivial group (no symmetry); the physics prior is the linear
                 conservation law y1 + y2 + y3 = 1, enforced by projection.

Equivariance is built by group averaging (the "symmetrisation" construction):
for a base map F and finite group G acting through rho on states,

    F_eq(x) = (1/|G|) sum_g rho(g) F(rho(g) x)

which satisfies F_eq(rho(g) x) = rho(g) F_eq(x) exactly, to machine
precision, for any base network F. Data augmentation (including the group
orbit of every training point in the loss) is the classical alternative; it
is evaluated as a baseline in the experiments.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# --------------------------------------------------------------------------- #
# Group actions (numpy, applied to batched states)
# --------------------------------------------------------------------------- #


class GroupAction:
    """A Z2 group {e, g} acting linearly on batched state arrays."""

    n_elements: int = 2

    def apply(self, x: np.ndarray, which: int) -> np.ndarray:
        raise NotImplementedError

    def apply_torch(self, x: torch.Tensor, which: int) -> torch.Tensor:
        raise NotImplementedError


class DiagonalReflection(GroupAction):
    """R = diag(+-1, ..., +-1) action, e.g. Lorenz (−1,−1,+1)."""

    def __init__(self, signs):
        self.signs = np.asarray(signs, dtype=float)
        self.signs_t = torch.tensor(self.signs, dtype=torch.float32)

    def apply(self, x, which):
        if which == 0:
            return x
        return x * self.signs

    def apply_torch(self, x, which):
        if which == 0:
            return x
        return x * self.signs_t.to(x.device)


class Negation(GroupAction):
    """x -> -x on all coordinates (pendulum (q,p) -> (-q,-p))."""

    def apply(self, x, which):
        return x if which == 0 else -x

    def apply_torch(self, x, which):
        return x if which == 0 else -x


class KSFlip(GroupAction):
    """(Su)(x) = -u(-x) on a periodic grid: reverse the array and negate."""

    def apply(self, x, which):
        if which == 0:
            return x
        return -np.roll(x[..., ::-1], 1, axis=-1)

    def apply_torch(self, x, which):
        if which == 0:
            return x
        return -torch.roll(torch.flip(x, dims=[-1]), 1, dims=-1)


# --------------------------------------------------------------------------- #
# Equivariant wrapper for torch modules
# --------------------------------------------------------------------------- #


class EquivariantWrapper(nn.Module):
    """Wraps a base network F into F_eq(x) = mean_g rho(g) F(rho(g) x).

    The wrapper is exact: F_eq commutes with the group action for any
    parameter values of the base network. Only Z2 groups are needed here,
    so the average has two terms.
    """

    def __init__(self, base: nn.Module, group: GroupAction):
        super().__init__()
        self.base = base
        self.group = group

    def forward(self, x):
        out = self.group.apply_torch(x, 0)
        # term for g = identity uses rho(g) F(rho(g) x) = F(x)
        out = out + self.group.apply_torch(self.base(x), 0)
        # term for the non-trivial element: rho(g) F(rho(g) x)
        gx = self.group.apply_torch(x, 1)
        out = out + self.group.apply_torch(self.base(gx), 1)
        return out / 2.0


# --------------------------------------------------------------------------- #
# Symmetry-aware normalisation
# --------------------------------------------------------------------------- #


def symmetry_aware_stats(X: np.ndarray, group: GroupAction) -> tuple:
    """Mean/std that make the affine normalisation commute with the group.

    Returns (mu, sigma) with the constraints imposed by the group orbit:
      * DiagonalReflection / Negation: coordinates in the same orbit get
        equal sigma and (where the sign flips) zero mean.
      * KSFlip: zero mean, single sigma.
    For trivial groups (None) plain per-coordinate statistics are returned.
    """
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-12
    if group is None:
        return mu, sd
    if isinstance(group, DiagonalReflection):
        signs = group.signs
        mu = np.where(signs < 0, 0.0, mu)          # orbit forces zero mean
        sd_flip = sd[signs < 0].mean() if (signs < 0).any() else None
        sd = np.where(signs < 0, sd_flip, sd)      # equal sigma within orbit
        return mu, sd
    if isinstance(group, Negation):
        return np.zeros_like(mu), np.full_like(sd, sd.mean())
    if isinstance(group, KSFlip):
        return np.zeros_like(mu), np.full_like(sd, sd.mean())
    return mu, sd
