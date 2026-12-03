"""Reference solver: 2D incompressible Euler / guiding-centre model.

    omega_t + u . grad omega = 0,   u = (d_y psi, -d_x psi),   -Lap psi = omega - <omega>

on a doubly periodic (possibly non-square) box. Fourier pseudo-spectral with
2/3 dealiasing and classical RK4, float64. This is the standard
high-accuracy method for this benchmark (the guiding-centre model of
Crouseilles, Mehrenberger & Sonnendrücker; Kelvin-Helmholtz instability).

The velocity convention matches `physics/coupling.py` exactly
(u = (-E_y, E_x) with E = -grad psi from `electric_field_2d`).

Invariants for validation: circulation int omega, energy 1/2 int psi omega,
enstrophy int omega^2 (all conserved by the PDE; the dealiased scheme keeps
energy/enstrophy to ~1e-8 until the cascade reaches the 2/3 cutoff).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class GCSolution:
    times: torch.Tensor     # [Nt]
    omega: torch.Tensor     # [Nt, Nx, Ny]
    x_grid: torch.Tensor    # [Nx]
    y_grid: torch.Tensor    # [Ny]
    energy: torch.Tensor    # [Nt]
    enstrophy: torch.Tensor  # [Nt]
    mode_amp: torch.Tensor  # [Nt] |omega_hat(k_x=1st mode, all k_y)| (growth)


def solve_guiding_center(problem, nx: int = 256, ny: int = 128,
                         dt: float = 0.01, save_times=None, device="cpu",
                         dtype=torch.float64, record_every: int = 0
                         ) -> GCSolution:
    lo, hi = problem.domain_lo(), problem.domain_hi()
    Lx, Ly = hi[0] - lo[0], hi[1] - lo[1]
    x = lo[0] + (Lx / nx) * torch.arange(nx, device=device, dtype=dtype)
    y = lo[1] + (Ly / ny) * torch.arange(ny, device=device, dtype=dtype)
    kx = (2 * torch.pi * torch.fft.fftfreq(nx, d=Lx / nx, device=device,
                                           dtype=dtype)).view(nx, 1)
    ky = (2 * torch.pi * torch.fft.fftfreq(ny, d=Ly / ny, device=device,
                                           dtype=dtype)).view(1, ny)
    k2 = kx ** 2 + ky ** 2
    k2s = torch.where(k2 == 0, torch.ones_like(k2), k2)
    inv_k2 = torch.where(k2 == 0, torch.zeros_like(k2), 1.0 / k2s)
    mask = ((kx.abs() < (2 / 3) * kx.abs().max())
            & (ky.abs() < (2 / 3) * ky.abs().max())).to(dtype)
    dA = (Lx / nx) * (Ly / ny)

    xx, yy = torch.meshgrid(x, y, indexing="ij")
    z = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    w_hat = torch.fft.fft2(problem.f0(z).reshape(nx, ny))

    def rhs(wh):
        ph = wh * inv_k2
        u = torch.fft.ifft2(1j * ky * ph).real
        v = torch.fft.ifft2(-1j * kx * ph).real
        wx = torch.fft.ifft2(1j * kx * wh).real
        wy = torch.fft.ifft2(1j * ky * wh).real
        return -torch.fft.fft2(u * wx + v * wy) * mask

    def diag(wh):
        w = torch.fft.ifft2(wh).real
        psi = torch.fft.ifft2(wh * inv_k2).real
        energy = 0.5 * (psi * w).sum() * dA
        enst = (w ** 2).sum() * dA
        # amplitude of the seeded k_x mode (index 1), all k_y
        amp = wh[1, :].abs().pow(2).sum().sqrt() / (nx * ny)
        return w, energy, enst, amp

    if save_times is None:
        save_times = problem.plot_times or [problem.t_final]
    save_times = sorted(set([0.0] + [float(s) for s in save_times]))
    t_end = max(save_times)
    n_steps = max(1, round(t_end / dt))
    dt = t_end / n_steps
    save_steps = {round(s / dt): s for s in save_times}
    if record_every:
        for n in range(0, n_steps + 1, record_every):
            save_steps.setdefault(n, n * dt)

    T, W, En, Es, Am = [], [], [], [], []

    def record(n, wh):
        w, e, s, a = diag(wh)
        T.append(n * dt); W.append(w.clone()); En.append(e); Es.append(s)
        Am.append(a)

    with torch.no_grad():
        if 0 in save_steps:
            record(0, w_hat)
        for n in range(1, n_steps + 1):
            k1 = rhs(w_hat)
            k2 = rhs(w_hat + dt / 2 * k1)
            k3 = rhs(w_hat + dt / 2 * k2)
            k4 = rhs(w_hat + dt * k3)
            w_hat = w_hat + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if n in save_steps:
                record(n, w_hat)
    order = sorted(range(len(T)), key=lambda i: T[i])
    return GCSolution(
        times=torch.tensor([T[i] for i in order], dtype=dtype),
        omega=torch.stack([W[i] for i in order]),
        x_grid=x, y_grid=y,
        energy=torch.stack([En[i] for i in order]),
        enstrophy=torch.stack([Es[i] for i in order]),
        mode_amp=torch.stack([Am[i] for i in order]))
