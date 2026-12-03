"""Collocation sampling.

Time is sampled as `n_slices` stratified slices per iteration, with
`n_per_slice` uniform phase-space points sharing each slice. Sharing time
values across points is what makes the self-consistent field affordable: one
Poisson solve per slice per iteration, fully batched.

Passing `weight_fn` (the current f_theta) switches each slice to a mixture:
`uniform_frac` of the points stay uniform, the rest are drawn from
`oversample * n` uniform candidates with probability proportional to
`weight_fn(t_slice, z)^weight_alpha` (Gumbel top-k, without replacement).
Weighting by f_theta at the slice time follows the support as it filaments.
The uniform share keeps the map constrained in the rest of the box, where
the field solve and the evaluation grids also look. No 1/w correction is
applied to the loss: concentrating the objective on the support is intended.

Passing `pushforward_fn` instead draws the non-uniform share as
z = Psi_theta^{-1}(t, z0) with z0 ~ f0^alpha, i.e. exact samples of
f_theta(t)^alpha for a volume-preserving map. This does not depend on a
candidate pool, so it does not degrade when the support is a tiny fraction
of the box (high dimension).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ..problems import Problem


@dataclass
class Batch:
    t: torch.Tensor           # [N] collocation times
    z: torch.Tensor           # [N, d] collocation points
    t_slices: torch.Tensor    # [n_slices] unique times
    slice_index: torch.Tensor  # [N] long, row of t_slices for each point


def sample_times(n_slices: int, t_max: float, device, dtype,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """Stratified times: one uniform draw per bin of [0, t_max] (sorted)."""
    u = torch.rand(n_slices, device=device, dtype=dtype, generator=generator)
    return (torch.arange(n_slices, device=device, dtype=dtype) + u) \
        * (t_max / n_slices)


def sample_collocation(problem: Problem, n_slices: int, n_per_slice: int,
                       device: torch.device, dtype: torch.dtype,
                       generator: torch.Generator | None = None, *,
                       weight_fn: Callable | None = None,
                       uniform_frac: float = 0.25,
                       oversample: int = 4,
                       weight_alpha: float = 1.0,
                       weight_floor: float = 1e-3,
                       t_slices: torch.Tensor | None = None,
                       pushforward_fn: Callable | None = None) -> Batch:
    """`t_slices` may be pre-drawn (time curriculum, sequential windows)."""
    if t_slices is None:
        t_slices = sample_times(n_slices, problem.t_final, device, dtype,
                                generator)

    lo = torch.tensor(problem.domain_lo(), device=device, dtype=dtype)
    hi = torch.tensor(problem.domain_hi(), device=device, dtype=dtype)
    d = problem.dim
    slice_index = torch.arange(n_slices, device=device).repeat_interleave(n_per_slice)

    if pushforward_fn is not None:
        n_w = n_per_slice - int(round(uniform_frac * n_per_slice))
        n_u = n_per_slice - n_w
        z_u = lo + (hi - lo) * torch.rand(n_slices, n_u, d, device=device,
                                          dtype=dtype, generator=generator)
        z0 = problem.sample_f0(n_slices * n_w, weight_alpha, device, dtype,
                               generator)
        with torch.no_grad():
            z_w = pushforward_fn(t_slices.repeat_interleave(n_w), z0)
        per = torch.tensor(problem.axis_periodic(), device=device)
        z_w = torch.where(per, torch.remainder(z_w - lo, hi - lo) + lo, z_w)
        z = torch.cat([z_u, z_w.view(n_slices, n_w, d)], dim=1) \
            .reshape(n_slices * n_per_slice, d)
        return Batch(t=t_slices[slice_index], z=z, t_slices=t_slices,
                     slice_index=slice_index)

    n_w = n_per_slice - int(round(uniform_frac * n_per_slice)) \
        if weight_fn is not None else 0
    if n_w <= 0:
        n = n_slices * n_per_slice
        z = lo + (hi - lo) * torch.rand(n, d, device=device, dtype=dtype,
                                        generator=generator)
        return Batch(t=t_slices[slice_index], z=z, t_slices=t_slices,
                     slice_index=slice_index)

    n_u = n_per_slice - n_w
    z_u = lo + (hi - lo) * torch.rand(n_slices, n_u, d, device=device,
                                      dtype=dtype, generator=generator)

    m = oversample * n_w
    cand = lo + (hi - lo) * torch.rand(n_slices, m, d, device=device,
                                       dtype=dtype, generator=generator)
    t_cand = t_slices.repeat_interleave(m)
    with torch.no_grad():
        f = weight_fn(t_cand, cand.reshape(-1, d))
    w = torch.nan_to_num(f.detach()).clamp_min(0).pow(weight_alpha) \
        .view(n_slices, m)
    # relative floor: scale-invariant, keeps the rest of the box reachable
    w = w + weight_floor * w.mean(dim=1, keepdim=True)
    ok = w.sum(dim=1, keepdim=True) > 0
    w = torch.where(ok, w, torch.ones_like(w))

    # weighted sampling without replacement = top-k of log w + Gumbel noise,
    # batched over slices
    g = torch.rand(n_slices, m, device=device, dtype=dtype, generator=generator)
    keys = torch.log(w) - torch.log(-torch.log(g.clamp(1e-12, 1 - 1e-6)))
    idx = keys.topk(n_w, dim=1).indices
    z_w = cand.gather(1, idx.unsqueeze(-1).expand(-1, -1, d))

    z = torch.cat([z_u, z_w], dim=1).reshape(n_slices * n_per_slice, d)
    return Batch(t=t_slices[slice_index], z=z, t_slices=t_slices,
                 slice_index=slice_index)
