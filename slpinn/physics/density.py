"""Grids, evaluation of f on tensor meshes and the charge density
rho(t, x) = int f dv (trapezoid weights on a uniform v-grid). Every function
evaluates the network in one flattened, chunked batch."""

from __future__ import annotations

import torch


def uniform_grid(lo: float, hi: float, n: int, device, dtype,
                 endpoint: bool = False) -> torch.Tensor:
    """Uniform grid on [lo, hi); periodic grids omit the right endpoint."""
    if endpoint:
        return torch.linspace(lo, hi, n, device=device, dtype=dtype)
    step = (hi - lo) / n
    return lo + step * torch.arange(n, device=device, dtype=dtype)


def trapezoid_weights(v: torch.Tensor) -> torch.Tensor:
    """Trapezoid quadrature weights for a uniform closed grid."""
    dv = v[1] - v[0]
    w = torch.full_like(v, dv)
    w[0] = 0.5 * dv
    w[-1] = 0.5 * dv
    return w


def eval_on_mesh(f_fn, t_slices: torch.Tensor, grids: list[torch.Tensor],
                 chunk_size: int = 1 << 18) -> torch.Tensor:
    """Evaluate f_fn on the tensor mesh (t_slices x grids[0] x ... x grids[-1]).

    f_fn(t [N], z [N, len(grids)]) -> [N]. Returns [Nt, *grid_shapes].
    """
    shape = [len(t_slices)] + [len(g) for g in grids]
    mesh = torch.meshgrid(t_slices, *grids, indexing="ij")
    tt = mesh[0].reshape(-1)
    z = torch.stack([m.reshape(-1) for m in mesh[1:]], dim=-1)
    outs = []
    for i in range(0, len(tt), chunk_size):
        outs.append(f_fn(tt[i:i + chunk_size], z[i:i + chunk_size]))
    return torch.cat(outs).view(*shape)


def rho_on_grid(f_fn, t_slices: torch.Tensor, x_grid: torch.Tensor,
                v_grid: torch.Tensor, v_weights: torch.Tensor,
                chunk_size: int = 1 << 18) -> torch.Tensor:
    """rho[Nt, Nx] = sum_v f(t, x, v) * w_v.

    f_fn(t, z) with t: [N], z: [N, 2] -> f: [N].
    """
    nt, nx, nv = len(t_slices), len(x_grid), len(v_grid)
    tt = t_slices.view(nt, 1, 1).expand(nt, nx, nv).reshape(-1)
    xx = x_grid.view(1, nx, 1).expand(nt, nx, nv).reshape(-1)
    vv = v_grid.view(1, 1, nv).expand(nt, nx, nv).reshape(-1)
    z = torch.stack([xx, vv], dim=-1)

    outs = []
    for i in range(0, len(tt), chunk_size):
        outs.append(f_fn(tt[i:i + chunk_size], z[i:i + chunk_size]))
    f = torch.cat(outs).view(nt, nx, nv)
    return torch.einsum("txv,v->tx", f, v_weights)
