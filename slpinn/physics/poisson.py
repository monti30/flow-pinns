"""Spectral Poisson solves on periodic grids (differentiable, batched).

Convention:

    -phi'' = rho - rho_bar,   E = -phi'   =>   E' = rho - rho_bar.

In Fourier space E_hat(k) = rho_hat(k) / (i k) for k != 0 and E_hat(0) = 0
(zero-mean field; the k = 0 mode also removes rho_bar). Everything is
torch.fft, batched over leading dimensions, and differentiable.
"""

from __future__ import annotations

import torch


def wavenumbers(n: int, length: float, device, dtype) -> torch.Tensor:
    """Angular wavenumbers 2*pi*fftfreq for a periodic grid of n points."""
    return 2.0 * torch.pi * torch.fft.fftfreq(n, d=length / n, device=device, dtype=dtype)


def electric_field(rho: torch.Tensor, length: float) -> torch.Tensor:
    """E on the same grid as rho (last dim), from E' = rho - rho_bar.

    rho: [..., Nx] real tensor on a uniform periodic grid of extent `length`.
    """
    n = rho.shape[-1]
    k = wavenumbers(n, length, rho.device, rho.dtype)
    rho_hat = torch.fft.fft(rho, dim=-1)
    ik = 1j * k
    ik_safe = torch.where(k == 0, torch.ones_like(ik), ik)
    e_hat = torch.where(k == 0, torch.zeros_like(rho_hat), rho_hat / ik_safe)
    return torch.fft.ifft(e_hat, dim=-1).real


def electric_field_2d(rho: torch.Tensor, lengths: tuple[float, float]
                      ) -> torch.Tensor:
    """E on the same grid as rho, from -Laplace(phi) = rho - rho_bar in 2D.

    rho: [..., Nx, Ny] real tensor on a uniform periodic grid.
    Returns E: [..., 2, Nx, Ny] with components (Ex, Ey) = -grad phi.
    In Fourier space: E_hat_j = -i k_j rho_hat / |k|^2, k = 0 mode zeroed.
    """
    nx, ny = rho.shape[-2], rho.shape[-1]
    kx = wavenumbers(nx, lengths[0], rho.device, rho.dtype).view(nx, 1)
    ky = wavenumbers(ny, lengths[1], rho.device, rho.dtype).view(1, ny)
    rho_hat = torch.fft.fft2(rho, dim=(-2, -1))
    k2 = kx ** 2 + ky ** 2
    k2_safe = torch.where(k2 == 0, torch.ones_like(k2), k2)
    phi_hat = torch.where(k2 == 0, torch.zeros_like(rho_hat), rho_hat / k2_safe)
    ex = torch.fft.ifft2(-1j * kx * phi_hat, dim=(-2, -1)).real
    ey = torch.fft.ifft2(-1j * ky * phi_hat, dim=(-2, -1)).real
    return torch.stack([ex, ey], dim=-3)


def interp_periodic_2d(values: torch.Tensor, x0s: tuple[float, float],
                       lengths: tuple[float, float], xq: torch.Tensor,
                       row_index: torch.Tensor) -> torch.Tensor:
    """Bilinear interpolation on a uniform periodic 2D grid, differentiable.

    values: [Nt, C, Nx, Ny] grid samples; xq: [N, 2] query positions;
    row_index: [N] long tensor selecting the Nt-row per query.
    Returns [N, C].
    """
    nx, ny = values.shape[-2], values.shape[-1]
    ux = (xq[:, 0] - x0s[0]) / (lengths[0] / nx)
    uy = (xq[:, 1] - x0s[1]) / (lengths[1] / ny)
    ix0 = torch.floor(ux).long()
    iy0 = torch.floor(uy).long()
    wx = ux - ix0.to(ux.dtype)
    wy = uy - iy0.to(uy.dtype)
    ix0, iy0 = ix0 % nx, iy0 % ny
    ix1, iy1 = (ix0 + 1) % nx, (iy0 + 1) % ny
    r = row_index
    v00 = values[r, :, ix0, iy0]
    v10 = values[r, :, ix1, iy0]
    v01 = values[r, :, ix0, iy1]
    v11 = values[r, :, ix1, iy1]
    wx, wy = wx.unsqueeze(-1), wy.unsqueeze(-1)
    return (v00 * (1 - wx) * (1 - wy) + v10 * wx * (1 - wy)
            + v01 * (1 - wx) * wy + v11 * wx * wy)


def interp_periodic(values: torch.Tensor, x0: float, length: float,
                    x_query: torch.Tensor, row_index: torch.Tensor | None = None
                    ) -> torch.Tensor:
    """Linear interpolation on a uniform periodic grid, differentiable.

    values: [Nx] or [Nt, Nx] grid samples (grid points x0 + j*length/Nx).
    x_query: [N] query positions; row_index: [N] long tensor selecting the
    row of `values` for each query (required when values is 2D).
    """
    n = values.shape[-1]
    dx = length / n
    u = (x_query - x0) / dx
    j0 = torch.floor(u).long()
    w = (u - j0.to(u.dtype))
    j0 = j0 % n
    j1 = (j0 + 1) % n
    if values.dim() == 1:
        v0, v1 = values[j0], values[j1]
    else:
        assert row_index is not None, "row_index required for batched values"
        v0 = values[row_index, j0]
        v1 = values[row_index, j1]
    return v0 * (1.0 - w) + v1 * w
