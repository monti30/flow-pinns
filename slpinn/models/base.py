"""Flow-map model interface.

Every model represents the *inverse* characteristic flow map

    Psi_theta(t, z) -> z0,      z = (x,) for d=1 or (x, v) for d=2,

with the hard constraint Psi_theta(0, z) = z (identity at t=0), enforced by
construction in each architecture (t-gated updates), never by a loss term.

Conventions
-----------
- t: shape [N] tensor, z: shape [N, d] tensor. All methods are batched.
- `logdet(t, z)` returns log |det d(Psi)/dz| with shape [N]. Models with unit
  Jacobian by construction return exact zeros without autodiff.
- `inverse(t, z0)` maps initial coordinates forward to time t (used to plot
  characteristics). Models without an analytic inverse use a batched Newton
  solve built on `spatial_jacobian`.
"""

from __future__ import annotations

import torch
from torch import nn


def _periodic_features(x: torch.Tensor, half_length: float) -> torch.Tensor:
    """Map a periodic coordinate to (sin, cos) features so conditioner MLPs
    see a continuous representation across the boundary."""
    w = torch.pi / half_length
    return torch.stack([torch.sin(w * x), torch.cos(w * x)], dim=-1)


class AxesEmbed(nn.Module):
    """Per-axis embedding of a block of coordinates z[:, :k] -> features.

    Axis j is embedded raw, or as (sin, cos) when half_lengths[j] is not None.
    Feature order is axis-major: [sincos(x_1..x_s), raw v_1..v_s] when only
    the x-block is periodic.
    """

    def __init__(self, half_lengths: list):
        super().__init__()
        self.half_lengths = list(half_lengths)

    @property
    def out_dim(self) -> int:
        return sum(2 if h is not None else 1 for h in self.half_lengths)

    def forward(self, z: torch.Tensor) -> torch.Tensor:  # [N, k] -> [N, out_dim]
        parts = []
        for j, h in enumerate(self.half_lengths):
            if h is None:
                parts.append(z[:, j:j + 1])
            else:
                parts.append(_periodic_features(z[:, j], h))
        return torch.cat(parts, dim=-1)


def default_half_lengths(dim: int, space_dim: int,
                         periodic_half_length: float | None) -> list:
    """Default convention: x-block periodic (shared half-length), v raw."""
    if dim == 1:
        return [periodic_half_length]
    return [periodic_half_length] * space_dim + [None] * (dim - space_dim)


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, width: int, depth: int,
                 zero_init_last: bool = False):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        last = nn.Linear(d, out_dim)
        if zero_init_last:
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class FlowMap(nn.Module):
    """Base class; subclasses set `dim` and implement forward()."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    # ---- Jacobian utilities -------------------------------------------------

    def spatial_jacobian(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """d(Psi)/dz, shape [N, d, d], via reverse-mode autodiff (vmapped)."""
        def single(t_i: torch.Tensor, z_i: torch.Tensor) -> torch.Tensor:
            return self.forward(t_i.unsqueeze(0), z_i.unsqueeze(0)).squeeze(0)

        jac_fn = torch.func.vmap(torch.func.jacrev(single, argnums=1))
        return jac_fn(t, z)

    def logdet(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """log |det d(Psi)/dz|, shape [N]. Generic autodiff fallback."""
        jac = self.spatial_jacobian(t, z)
        return torch.logdet(jac).nan_to_num(nan=0.0)

    # ---- Inverse (forward-in-time characteristics) --------------------------

    def inverse(self, t: torch.Tensor, z0: torch.Tensor,
                newton_iters: int = 30, tol: float = 1e-10,
                init: torch.Tensor | None = None,
                damped: bool = False) -> torch.Tensor:
        """Solve Psi(t, z) = z0 for z with a batched Newton method.

        Subclasses with analytic inverses override this. Runs under
        enable_grad internally but detaches its output. Default: full Newton
        steps from z = z0, which can diverge when the solution is far from z0.
        `init` gives another starting point; `damped` halves the step of the
        samples whose residual would grow, and stops at the round-off level
        of the dtype.
        """
        z = (z0 if init is None else init).detach().clone()
        if damped:
            return self._inverse_damped(t, z0.detach(), z, newton_iters, tol)
        with torch.enable_grad():
            for _ in range(newton_iters):
                residual = self.forward(t, z) - z0
                if residual.abs().max() < tol:
                    break
                jac = self.spatial_jacobian(t, z)
                step = torch.linalg.solve(jac, residual.unsqueeze(-1)).squeeze(-1)
                # detached: same iterates, and the graph of one iteration is
                # freed before the next (the output is detached anyway)
                z = (z - step).detach()
        return z.detach()

    def _inverse_damped(self, t, z0, z, newton_iters, tol):
        tol = max(tol, 8.0 * torch.finfo(z.dtype).eps
                  * (1.0 + float(z0.abs().max())))
        with torch.no_grad():
            res = self.forward(t, z) - z0
        for _ in range(newton_iters):
            if res.abs().max() < tol:
                break
            with torch.enable_grad():
                jac = self.spatial_jacobian(t, z).detach()
            with torch.no_grad():
                step = torch.linalg.solve(jac, res.unsqueeze(-1)).squeeze(-1)
                lam = torch.ones_like(z[:, :1])
                norm = res.norm(dim=-1, keepdim=True)
                for _ in range(8):
                    z_new = z - lam * step
                    res_new = self.forward(t, z_new) - z0
                    worse = res_new.norm(dim=-1, keepdim=True) > norm
                    if not worse.any():
                        break
                    lam = torch.where(worse, 0.5 * lam, lam)
                else:
                    z_new = z - lam * step
                    res_new = self.forward(t, z_new) - z0
                z, res = z_new, res_new
        return z.detach()
