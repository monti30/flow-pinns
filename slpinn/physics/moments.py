"""Velocity moments of f in 1D1V (BGK relaxation target).

Moments on an x-grid with a velocity quadrature,

    rho = sum_q w_q f(x, v_q),  m1 = sum_q w_q v_q f,  m2 = sum_q w_q v_q^2 f,

with uniform nodes on [v_lo, v_hi) and weight dv ("trapz", the periodic
convention of the spectral solvers).
"""

from __future__ import annotations

import math

import torch

from .density import uniform_grid


def velocity_rule(v_lo: float, v_hi: float, n: int, rule: str, device, dtype):
    if rule == "trapz":
        v = uniform_grid(v_lo, v_hi, n, device, dtype)
        w = torch.full_like(v, (v_hi - v_lo) / n)
        return v, w
    raise ValueError(f"unknown velocity rule {rule!r}")


def maxwellian(rho, u, T, v):
    """Local Maxwellian rho / (2 pi T)^{s/2} exp(-|v - u|^2 / (2 T)).

    rho, T: [N]; u, v: [N, s]."""
    T = T.clamp_min(1e-6)
    return rho * torch.exp(-0.5 * (v - u).pow(2).sum(-1) / T) \
        / (2.0 * math.pi * T) ** (0.5 * v.shape[-1])


@torch.no_grad()
def moments_1d(f_fn, times: torch.Tensor, x_grid: torch.Tensor,
               v_nodes: torch.Tensor, v_weights: torch.Tensor,
               chunk: int = 1 << 20) -> torch.Tensor:
    """(rho, m1, m2) of f on (times x x-grid): [Nt, 3, Nx]."""
    nx, q = len(x_grid), len(v_nodes)
    z = torch.stack([x_grid.repeat_interleave(q), v_nodes.repeat(nx)], dim=-1)
    out = torch.empty(len(times), 3, nx, device=z.device, dtype=z.dtype)
    for it, t in enumerate(times):
        parts = []
        for s in range(0, len(z), chunk):
            zc = z[s:s + chunk]
            parts.append(f_fn(torch.full((len(zc),), float(t), device=z.device,
                                         dtype=z.dtype), zc))
        f = torch.cat(parts).view(nx, q) * v_weights
        out[it, 0] = f.sum(-1)
        out[it, 1] = f @ v_nodes
        out[it, 2] = f @ v_nodes.pow(2)
    return out


def primitive_1d(m: torch.Tensor) -> torch.Tensor:
    """(rho, m1, m2) -> (rho, u, T) along dim -2 (C = 3); rho T = m2 - rho u^2."""
    rho = m[..., 0:1, :]
    u = m[..., 1:2, :] / rho.clamp_min(1e-12)
    T = m[..., 2:3, :] / rho.clamp_min(1e-12) - u.pow(2)
    return torch.cat([rho, u, T], dim=-2)
