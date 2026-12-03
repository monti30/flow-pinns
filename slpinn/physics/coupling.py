"""Self-consistent field couplings (one Eulerian solve per time slice).

`FieldCoupling(problem, nx, nv)` exposes

    grid(f_fn, t_slices)            -> field on the Eulerian grid, per slice
    at(grid, z, slice_index)        -> field at collocation points

Kinds
-----
vlasov_poisson (1D1V)
    rho = int f dv on an (x x v) quadrature, E' = rho - rho_bar spectrally.
guiding_center (z = (x, y), both periodic, box may be non-square)
    f is the vorticity omega on the (x, y) plane (no marginalisation):
    -Lap psi = omega - <omega>, u = grad^perp psi = (d_y psi, -d_x psi).
    `electric_field_2d` returns E = -grad phi for -Lap phi = rho, so
    u = (-E_y, E_x). Returns the velocity [N, 2] itself.

`MomentCoupling` (BGK, 1D1V): (rho, u, T) of f on an x-grid, for the
local-Maxwellian relaxation target.

`FieldTable`: the field (or moments) on a fixed table of n_t times, refreshed
every K iterations by a damped Picard update  F <- (1 - beta) F + beta F_new,
and linearly interpolated in time at the sampled slices.
"""

from __future__ import annotations

import torch

from .density import eval_on_mesh, rho_on_grid, trapezoid_weights, uniform_grid
from .moments import moments_1d, primitive_1d, velocity_rule
from .poisson import (electric_field, electric_field_2d, interp_periodic,
                      interp_periodic_2d)


class FieldCoupling:
    def __init__(self, problem, nx: int, nv: int, device, dtype):
        self.p = p = problem
        self.kind = problem.field_kind
        if self.kind == "guiding_center":
            lo, hi = p.domain_lo(), p.domain_hi()
            self.lo = (lo[0], lo[1])
            self.lengths = (hi[0] - lo[0], hi[1] - lo[1])
            self.grids = [uniform_grid(lo[0], hi[0], nx, device, dtype),
                          uniform_grid(lo[1], hi[1], nv, device, dtype)]
            return
        if p.space_dim != 1:
            raise NotImplementedError("Vlasov-Poisson coupling: 1D1V only")
        self.x_grid = uniform_grid(p.x_lo, p.x_hi, nx, device, dtype)
        self.v_grid = torch.linspace(p.v_lo, p.v_hi, nv, device=device, dtype=dtype)
        self.v_weights = trapezoid_weights(self.v_grid)

    def grid(self, f_fn, t_slices: torch.Tensor) -> torch.Tensor:
        p = self.p
        if self.kind == "guiding_center":
            omega = eval_on_mesh(f_fn, t_slices, self.grids)      # [Nt, Nx, Ny]
            e = electric_field_2d(omega, self.lengths)            # [Nt, 2, Nx, Ny]
            return torch.stack([-e[:, 1], e[:, 0]], dim=1)        # u = (-Ey, Ex)
        rho = rho_on_grid(f_fn, t_slices, self.x_grid, self.v_grid,
                          self.v_weights)
        return electric_field(rho, p.length)

    def at(self, grid: torch.Tensor, z: torch.Tensor,
           slice_index: torch.Tensor) -> torch.Tensor:
        p = self.p
        if self.kind == "guiding_center":
            return interp_periodic_2d(grid, self.lo, self.lengths, z[:, :2],
                                      slice_index)
        return interp_periodic(grid, p.x_lo, p.length, z[:, 0], slice_index)


class MomentCoupling:
    """(rho, u, T) of f on an x-grid, [Nt, 3, N] (BGK relaxation target)."""

    def __init__(self, problem, nx: int, nv: int, device, dtype,
                 quad: str = "trapz"):
        p = self.p = problem
        if p.space_dim != 1:
            raise NotImplementedError("moment coupling: 1D1V only")
        self.x_grid = uniform_grid(p.x_lo, p.x_hi, nx, device, dtype)
        self.v_nodes, self.v_w = velocity_rule(p.v_lo, p.v_hi, nv, quad,
                                               device, dtype)

    def grid(self, f_fn, times):
        prim = primitive_1d(moments_1d(f_fn, times, self.x_grid,
                                       self.v_nodes, self.v_w))
        # a partially trained f can give non-physical moments (rho <= 0,
        # T <= 0); clamp to a band around the bulk, inactive whenever the
        # moments are physical
        rho, u, T = prim[:, 0:1], prim[:, 1:2], prim[:, 2:3]
        r_ref = rho.median().clamp_min(1e-6)
        T_ref = T.median().clamp_min(1e-6)
        rho = rho.clamp(0.05 * r_ref, 20.0 * r_ref)
        T = T.clamp(0.1 * T_ref, 10.0 * T_ref)
        u = u.clamp(-3.0 * T_ref.sqrt(), 3.0 * T_ref.sqrt())
        return torch.cat([rho, u, T], dim=1)                 # [Nt, 3, N]

    def at(self, grid, z, slice_index):
        p = self.p
        return torch.stack([interp_periodic(grid[:, c], p.x_lo, p.length,
                                            z[:, 0], slice_index)
                            for c in range(3)], dim=-1)      # [N, 3]


class FieldTable:
    """Field / moments on a fixed time table with damped Picard refresh."""

    def __init__(self, compute, t_final: float, n_times: int, relax: float,
                 device, dtype, time_chunk: int = 4):
        self.compute = compute
        self.times = torch.linspace(0.0, t_final, n_times, device=device,
                                    dtype=dtype)
        self.relax = relax
        self.values = None
        self.time_chunk = time_chunk
        self.n_refresh = 0

    @torch.no_grad()
    def refresh(self, f_fn, window=None) -> None:
        """Recompute the table. With `window=(t_lo, t_hi)` (sequential
        windows) only the entries that can change are recomputed: earlier
        windows are frozen and later ones are not used yet."""
        if self.values is None or window is None:
            idx = torch.arange(len(self.times), device=self.times.device)
        else:
            dt = float(self.times[1] - self.times[0])
            m = (self.times >= window[0] - dt) & (self.times <= window[1] + dt)
            idx = m.nonzero(as_tuple=True)[0]
        parts = [self.compute(f_fn, self.times[idx[i:i + self.time_chunk]])
                 for i in range(0, len(idx), self.time_chunk)]
        new = torch.cat(parts).detach()
        if self.values is None:
            self.values = new
        elif self.relax >= 1.0:
            self.values[idx] = new
        else:
            self.values[idx] = (1.0 - self.relax) * self.values[idx] + self.relax * new
        self.n_refresh += 1

    def at_times(self, t: torch.Tensor) -> torch.Tensor:
        """Linear interpolation in time: [n] -> [n, *field_shape]."""
        T = self.times
        u = (t - T[0]) / (T[1] - T[0])
        i0 = torch.floor(u).long().clamp(0, len(T) - 2)
        w = (u - i0.to(u.dtype)).clamp(0.0, 1.0)
        shape = (-1,) + (1,) * (self.values.dim() - 1)
        return (self.values[i0] * (1 - w).view(shape)
                + self.values[i0 + 1] * w.view(shape))
