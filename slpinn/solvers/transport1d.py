"""Reference solver for 1D periodic linear transport with sources,

    f_t + a(t, x) f_x = S(t, x) f + g(t, x),     x in [lo, hi) periodic.

Fourier pseudo-spectral in x, classical RK4 in time, float64. Products are
formed in physical space and the 2/3 rule is applied to the right-hand side.
`a`, `S`, `g` are read from the Problem (`phase_velocity(t, z, None)[:, 0]`,
`rate`, `forcing`), so the reference solves the PDE that the trainer sees.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Solution1D:
    times: torch.Tensor   # [Nt]
    f: torch.Tensor       # [Nt, Nx]
    x_grid: torch.Tensor  # [Nx]


def solve_transport_1d(problem, nx: int = 1024, dt: float = 1e-3,
                       save_times=None, device="cpu",
                       dtype=torch.float64) -> Solution1D:
    lo, hi = problem.x_lo, problem.x_hi
    L = hi - lo
    x = lo + (L / nx) * torch.arange(nx, device=device, dtype=dtype)
    k = 2.0 * torch.pi * torch.fft.fftfreq(nx, d=L / nx, device=device,
                                           dtype=dtype)
    dealias = (k.abs() < (2.0 / 3.0) * k.abs().max()).to(dtype)

    z = x.unsqueeze(-1)

    def rhs(t: float, f_hat: torch.Tensor) -> torch.Tensor:
        tt = torch.full((nx,), t, device=device, dtype=dtype)
        f = torch.fft.ifft(f_hat).real
        fx = torch.fft.ifft(1j * k * f_hat).real
        a = problem.phase_velocity(tt, z, None)[:, 0]
        out = -a * fx
        if problem.rate is not None:
            out = out + problem.rate(tt, z) * f
        if problem.forcing is not None:
            out = out + problem.forcing(tt, z)
        return torch.fft.fft(out) * dealias

    if save_times is None:
        save_times = problem.plot_times or [problem.t_final]
    save_times = sorted(set([0.0] + [float(s) for s in save_times]))
    t_end = max(save_times)
    n_steps = max(1, round(t_end / dt))
    dt = t_end / n_steps
    save_steps = {round(s / dt): s for s in save_times}

    f_hat = torch.fft.fft(problem.f0(z))
    out_t, out_f = [], []
    if 0 in save_steps:
        out_t.append(0.0)
        out_f.append(torch.fft.ifft(f_hat).real.clone())
    with torch.no_grad():
        for n in range(1, n_steps + 1):
            t = (n - 1) * dt
            k1 = rhs(t, f_hat)
            k2 = rhs(t + dt / 2, f_hat + dt / 2 * k1)
            k3 = rhs(t + dt / 2, f_hat + dt / 2 * k2)
            k4 = rhs(t + dt, f_hat + dt * k3)
            f_hat = f_hat + dt / 6 * (k1 + 2 * (k2 + k3) + k4)
            if n in save_steps:
                out_t.append(n * dt)
                out_f.append(torch.fft.ifft(f_hat).real.clone())
    return Solution1D(times=torch.tensor(out_t, dtype=dtype),
                      f=torch.stack(out_f), x_grid=x)
