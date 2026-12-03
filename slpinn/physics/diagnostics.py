"""Invariants of the solution computed from grid samples."""

from __future__ import annotations

import torch


def casimirs_from_f_grid(f: torch.Tensor, cell: float) -> dict[str, torch.Tensor]:
    """Casimir invariants of transport by a volume-preserving flow, from
    samples f[Nt, *grid] on a uniform grid of cell volume `cell`:
    mass int f, squared L2 norm int f^2, entropy -int f ln f (over f > 0),
    and the extrema. Each value is a [Nt] series (midpoint quadrature)."""
    flat = f.reshape(f.shape[0], -1)
    pos = flat.clamp_min(0.0)
    ent = -(torch.where(pos > 0, pos * torch.log(pos.clamp_min(1e-300)),
                        torch.zeros_like(pos))).sum(-1) * cell
    return {"mass": flat.sum(-1) * cell, "l2": flat.pow(2).sum(-1) * cell,
            "entropy": ent, "min": flat.min(-1).values, "max": flat.max(-1).values}
