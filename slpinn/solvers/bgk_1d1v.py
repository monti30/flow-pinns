"""Reference solver for the 1D1V BGK equation on a periodic interval.

    f_t + v f_x = nu (M[f] - f),
    M[f] = rho / sqrt(2 pi T) exp(-(v - u)^2 / (2 T)),

with (rho, u, T) the density, mean velocity and temperature of f (one
velocity degree of freedom: rho T = int (v - u)^2 f dv).

Strang splitting, both sub-steps exact in time:

    transport h/2   f(x, v) <- f(x - v h / 2, v)       (Fourier shift in x)
    relaxation h    f <- M[f] + e^{-nu h} (f - M[f])   (BGK conserves the
                    moments, so M[f] is constant during the relaxation)
    transport h/2

The velocity grid is uniform on [v_lo, v_hi) with weight dv (the convention of
`semi_lagrangian.solve_reference`); the rule is spectrally accurate as long
as f vanishes at the ends of the box. float64.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..physics.density import uniform_grid


@dataclass
class BGKSolution:
    times: torch.Tensor     # [Nt]
    f: torch.Tensor         # [Nt, Nx, Nv]
    x_grid: torch.Tensor    # [Nx]
    v_grid: torch.Tensor    # [Nv]
    moments: torch.Tensor   # [Nt, 3, Nx]  (rho, u, T)


def moments_of(f: torch.Tensor, v: torch.Tensor, dv: float) -> torch.Tensor:
    """(rho, u, T) of f [..., Nx, Nv] -> [..., 3, Nx]."""
    rho = f.sum(-1) * dv
    u = (f * v).sum(-1) * dv / rho
    T = (f * v ** 2).sum(-1) * dv / rho - u ** 2
    return torch.stack([rho, u, T], dim=-2)


def maxwellian_1d(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """m [3, Nx] -> M [Nx, Nv]."""
    rho, u, T = m[0, :, None], m[1, :, None], m[2, :, None]
    return rho / torch.sqrt(2.0 * math.pi * T) * torch.exp(-0.5 * (v - u) ** 2 / T)


@torch.no_grad()
def solve_bgk_1d1v(problem, nx: int = 512, nv: int = 256, dt: float = 1e-3,
                   save_times=None, device="cpu",
                   dtype=torch.float64) -> BGKSolution:
    if not problem.moment_source or problem.space_dim != 1:
        raise ValueError(f"{problem.name} is not a 1D1V BGK problem")
    nu = float(problem.relax_nu)
    length = problem.length
    x = uniform_grid(problem.x_lo, problem.x_hi, nx, device, dtype)
    v = uniform_grid(problem.v_lo, problem.v_hi, nv, device, dtype)
    dv = (problem.v_hi - problem.v_lo) / nv
    kx = 2.0 * torch.pi * torch.fft.fftfreq(nx, d=length / nx, device=device,
                                            dtype=dtype)

    xx, vv = torch.meshgrid(x, v, indexing="ij")
    f = problem.f0(torch.stack([xx.reshape(-1), vv.reshape(-1)], -1)).reshape(nx, nv)

    def transport(f_now, h):
        phase = torch.exp(-1j * kx[:, None] * v[None, :] * h)
        return torch.fft.ifft(torch.fft.fft(f_now, dim=0) * phase, dim=0).real

    def relax(f_now, h):
        M = maxwellian_1d(moments_of(f_now, v, dv), v)
        return M + math.exp(-nu * h) * (f_now - M)

    if save_times is None:
        save_times = problem.plot_times or [problem.t_final]
    save_times = sorted(set([0.0] + [float(s) for s in save_times]))
    n_steps = max(1, round(problem.t_final / dt))
    dt = problem.t_final / n_steps
    save_steps = {round(s / dt): s for s in save_times}

    out_f, out_t = [], []
    if 0 in save_steps:
        out_f.append(f.clone()); out_t.append(0.0)
    for step in range(1, n_steps + 1):
        f = transport(f, 0.5 * dt)
        f = relax(f, dt)
        f = transport(f, 0.5 * dt)
        if step in save_steps:
            out_f.append(f.clone()); out_t.append(step * dt)
    fs = torch.stack(out_f)
    return BGKSolution(times=torch.tensor(out_t, device=device, dtype=dtype),
                       f=fs, x_grid=x, v_grid=v, moments=moments_of(fs, v, dv))
