"""Full-grid solver in 3D3V (6D phase space): spectral semi-Lagrangian
with a prescribed field.

f is stored on the full tensor grid N_x^3 x N_v^3 (x periodic, v treated as
periodic on [v_lo, v_hi), f ~ 0 at the edges); its memory grows as N^6.
Strang splitting per step h:

    drift h/2 (3 exact FFT shifts along x_i by v_i h/2)
    kick h    (prescribed E at the midpoint time, 3 exact FFT shifts along v_j)
    drift h/2

Every shift is a single-axis phase multiplication applied in contiguous
slabs (`semi_lagrangian._shift_axis`), so peak memory is sizeof(f) + O(chunk).
Nothing 6D is stored besides f itself: an `observer(t, f, ctx)` callback
computes reduced diagnostics (errors against a reference) slab-wise at the
save times.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import torch

from ..physics.density import uniform_grid
from .semi_lagrangian import _shift_axis


@dataclass
class Solve6D:
    n: int
    nv: int
    dt: float
    steps: int
    seconds: float                 # stepping wall-clock (observer excluded)
    peak_bytes: int                # CUDA peak allocated; on the cpu the peak
                                   # resident memory of the process (stepping)
    f_bytes: int                   # size of the 6D state
    records: list = field(default_factory=list)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def slab_width(n_per_index: int, budget: int) -> int:
    return max(1, budget // max(1, n_per_index))


def flat_points(x, v, a: int, b: int) -> torch.Tensor:
    """Points of f.view(n*n, -1)[a:b] (flattened (x_1, x_2) index, then
    x_3, v_1, v_2, v_3 in memory order): [(b-a) * n * nv^3, 6]. Slabs over the
    flattened pair are n times finer than slabs over x_1 alone, which keeps
    the coordinate buffers small at N = 40 (n * nv^3 = 2.6e6 points)."""
    n = len(x)
    inner = torch.stack([m.reshape(-1) for m in
                         torch.meshgrid(x, v, v, v, indexing="ij")], -1)
    idx = torch.arange(a, b, device=x.device)
    x12 = torch.stack([x[idx // n], x[idx % n]], -1)
    return torch.cat([x12.repeat_interleave(len(inner), 0),
                      inner.repeat(len(idx), 1)], -1)


def flat_points_axes(grids, a: int, b: int) -> torch.Tensor:
    """Like flat_points but with a separate 1D grid per axis (6 grids)."""
    n = len(grids[0])
    inner = torch.stack([m.reshape(-1) for m in
                         torch.meshgrid(*grids[2:], indexing="ij")], -1)
    idx = torch.arange(a, b, device=grids[0].device)
    x12 = torch.stack([grids[0][idx // n], grids[1][idx % n]], -1)
    return torch.cat([x12.repeat_interleave(len(inner), 0),
                      inner.repeat(len(idx), 1)], -1)


def solve_3d3v(problem, n: int, nv: int | None = None, dt: float = 0.1,
               save_times=None, device="cpu", dtype=torch.float64,
               chunk_mib: float = 256.0, observer=None,
               point_budget: int = 1 << 22) -> Solve6D:
    device = torch.device(device)
    nv = nv or n
    L = problem.length
    Lv = problem.v_hi - problem.v_lo
    x = uniform_grid(problem.x_lo, problem.x_hi, n, device, dtype)
    v = uniform_grid(problem.v_lo, problem.v_hi, nv, device, dtype)
    kx = 2 * math.pi * torch.fft.fftfreq(n, d=L / n, device=device, dtype=dtype)
    kv = 2 * math.pi * torch.fft.fftfreq(nv, d=Lv / nv, device=device, dtype=dtype)
    dv3 = (Lv / nv) ** 3
    bytes_per = 4 * (torch.finfo(dtype).bits // 8)
    chunk_elems = max(1, int(chunk_mib * 2 ** 20 / bytes_per))
    per_x1 = n * n * nv ** 3
    w_pts = slab_width(per_x1, point_budget)
    w_flat = slab_width(n * nv ** 3, point_budget)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    f = torch.empty((n, n, n, nv, nv, nv), device=device, dtype=dtype)
    f2 = f.view(n * n, -1)
    for a in range(0, n * n, w_flat):
        b = min(a + w_flat, n * n)
        f2[a:b] = problem.f0(flat_points(x, v, a, b)).view(b - a, -1)

    def axis_shape(dim, size):
        sh = [1] * 6
        sh[dim] = size
        return sh

    def drift(h):
        for i in range(3):
            ph = torch.exp(-1j * kx.view(axis_shape(i, n))
                           * v.view(axis_shape(3 + i, nv)) * h)
            _shift_axis(f, i, ph, chunk_dim=1 if i == 0 else 0,
                        chunk_elems=chunk_elems)

    def kick(E, h):
        for j in range(3):
            ph = torch.exp(-1j * E[j].view(n, n, n, 1, 1, 1)
                           * kv.view(axis_shape(3 + j, nv)) * h)
            _shift_axis(f, 3 + j, ph, chunk_dim=0, chunk_elems=chunk_elems)
            del ph

    if problem.has_field or problem.has_source:
        raise NotImplementedError("solve_3d3v: prescribed fields without sources")
    x3 = torch.cartesian_prod(x, x, x)          # spatial points of the force

    if save_times is None:
        save_times = problem.plot_times or [problem.t_final]
    save_times = sorted(set([0.0] + [float(s) for s in save_times]))
    t_end = max(save_times)
    n_steps = max(1, round(t_end / dt))
    dt = t_end / n_steps
    save_steps = {round(s / dt): s for s in save_times}
    last = max(save_steps)

    ctx = {"x": x, "v": v, "kx": kx, "kv": kv, "n": n, "nv": nv, "L": L,
           "Lv": Lv, "dv3": dv3, "w_pts": w_pts, "w_flat": w_flat, "chunk_elems": chunk_elems}
    records = []

    def observe(step):
        if observer is None:
            return
        t_now = step * dt
        ctx["final"] = step == last
        ctx["t_now"] = t_now
        records.append(observer(t_now, f, ctx))

    stepping = 0.0
    peak = 0
    progress = int(os.environ.get("SLPINN_PROGRESS", "0"))   # print every k steps
    with torch.no_grad():
        if 0 in save_steps:
            observe(0)
        for step in range(1, n_steps + 1):
            _sync(device)
            if device.type == "cuda":
                # peak memory of the *solver* (state + stepping buffers);
                # diagnostics in the observer are excluded
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            t_a = (step - 1) * dt
            drift(0.5 * dt)
            if problem.external_field is not None:
                E = problem.external_field(
                    torch.full((len(x3),), t_a + 0.5 * dt, device=device,
                               dtype=dtype), x3).T.reshape(3, n, n, n)
                kick(E, dt)
                del E
            drift(0.5 * dt)
            _sync(device)
            stepping += time.perf_counter() - t0
            if device.type == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated(device))
            elif step <= 2:
                # resident memory after the first steps: the state, the buffers
                # of the shifts and whatever the caller holds (reference
                # tables), before the observers of the later times add theirs
                import resource
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            if progress and (step <= 3 or step % progress == 0):
                print(f"[solve_3d3v n={n}] step {step}/{n_steps}  "
                      f"{stepping / step:.1f} s/step  stepping {stepping / 3600:.2f} h",
                      flush=True)
            if step in save_steps:
                observe(step)

    f_bytes = f.numel() * f.element_size()
    ctx.clear()          # break the f <- closures <- ctx reference cycle
    del f, f2
    return Solve6D(n=n, nv=nv, dt=dt, steps=n_steps, seconds=stepping,
                   peak_bytes=peak, f_bytes=f_bytes, records=records)


# Sub-cell offsets per axis for the off-grid evaluation. Deliberately
# irrational and different per axis: a symmetric half-cell offset can sit on
# an aliasing resonance (k t dv / 2 pi ~ integer) where the aliased
# interpolant happens to agree with the truth at exactly those points.
OFFGRID_FRAC = (0.3819660, 0.6180340, 0.2763932, 0.4142136, 0.7320508, 0.1547005)


def stagger_inplace(f: torch.Tensor, ctx) -> None:
    """Shift f to the off-grid points x_j + theta_a dx (theta_a =
    OFFGRID_FRAC[a]) in all six axes: the trigonometric interpolant of the
    grid data evaluated off the grid (destroys f — final time only)."""
    n, nv = ctx["n"], ctx["nv"]
    dx, dv = ctx["L"] / n, ctx["Lv"] / nv
    for dim in range(6):
        k = ctx["kx"] if dim < 3 else ctx["kv"]
        h = dx if dim < 3 else dv
        sh = [1] * 6
        sh[dim] = len(k)
        ph = torch.exp(1j * k.view(sh) * OFFGRID_FRAC[dim] * h)
        _shift_axis(f, dim, ph, chunk_dim=1 if dim == 0 else 0,
                    chunk_elems=ctx["chunk_elems"])
