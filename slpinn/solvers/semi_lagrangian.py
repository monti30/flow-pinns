"""Reference solver: spectral semi-Lagrangian Vlasov (Cheng-Knorr).

Strang splitting per step dt:

    1. half drift:  f(x, v) <- f(x - v dt/2, v)      (spectral shift in x, exact)
    2. field:       rho -> E via spectral Poisson, or the problem's prescribed
                    `external_field` evaluated at the *midpoint* time
                    t_n + dt/2 (keeps the splitting 2nd order for a
                    time-dependent drive)
    3. full kick:   f(x, v) <- f(x, v - E(x) dt)     (spectral shift in v, exact)
    4. half drift again.

Both sub-steps are constant-coefficient advections, performed as exact FFT
phase shifts, so the only errors are O(dt^2) splitting and spectral aliasing
from under-resolved filamentation. The v-interval is treated as periodic,
valid because f ~ 0 at the v-boundaries. float64 on cpu/cuda.

Memory (2D-2V). The state is n^4; naively transforming both spatial (or both
velocity) axes at once needs a full n^4 *complex* buffer plus an n^4 phase
tensor, i.e. ~4x the state. Instead each half-step is applied as four
separable single-axis shifts, whose phases depend on at most three axes
([n,1,n,1] for the drifts, [n,n,n,1] for the kicks), each executed in
contiguous slabs sized by `chunk_mib`. The shifts are independent
translations, so splitting them is exact. Peak memory is sizeof(f) + O(chunk).
The same single-axis shift is used by the 3D3V solver (`sl_3d3v`).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

from ..physics.density import uniform_grid
from ..physics.poisson import electric_field
from ..problems import Problem


@dataclass
class ReferenceSolution:
    times: torch.Tensor    # [Ns]
    f: torch.Tensor        # [Ns, Nx, Nv] (1D-1V) or [Ns, Nx, Ny, Nvx, Nvy]
    x_grid: torch.Tensor   # [Nx] (shared per spatial axis in 2D)
    v_grid: torch.Tensor   # [Nv] (shared per velocity axis in 2D)
    e_grid: torch.Tensor   # [Ns, Nx] or [Ns, 2, Nx, Ny] field at saved times


def _slab_width(elems_per_index: int, chunk_elems: int) -> int:
    """How many indices along the chunk axis fit in the element budget."""
    return max(1, chunk_elems // max(1, elems_per_index))


def _shift_axis(f: torch.Tensor, dim: int, phase: torch.Tensor,
                chunk_dim: int, chunk_elems: int) -> torch.Tensor:
    """In-place exact FFT phase shift of `f` along `dim`, applied in slabs.

    `phase` must broadcast against f; along `chunk_dim` it is either of size 1
    (constant, reused) or full length (sliced with the slab). `chunk_dim` must
    differ from `dim` so no slab ever cuts the transformed axis.
    """
    workers = int(os.environ.get("SLPINN_CPU_WORKERS", "1"))
    if workers > 1 and f.device.type == "cpu" and f.dim() >= 4:
        return _shift_axis_threads(f, dim, phase, workers)
    n = f.shape[chunk_dim]
    step = _slab_width(f.numel() // n, chunk_elems)
    sliced = phase.shape[chunk_dim] == n
    for s in range(0, n, step):
        w = min(step, n - s)
        blk = f.narrow(chunk_dim, s, w)
        ph = phase.narrow(chunk_dim, s, w) if sliced else phase
        blk.copy_(torch.fft.ifft(torch.fft.fft(blk, dim=dim) * ph, dim=dim).real)
    return f


def _one_thread() -> None:
    torch.set_num_threads(1)       # per worker thread (OpenMP): no nested teams


def _shift_axis_threads(f: torch.Tensor, dim: int, phase: torch.Tensor,
                        workers: int, block_elems: int = 1 << 20) -> torch.Tensor:
    """`_shift_axis` on the CPU with the blocks processed by a thread pool.

    Opt-in (SLPINN_CPU_WORKERS > 1), for grids that do not fit on a GPU: the
    single-axis FFT of torch does not scale with the intra-op threads, so the
    array is cut into blocks of about `block_elems` values along three axes
    other than `dim` and the blocks are transformed concurrently (torch
    releases the GIL). The data are real, so the transform is rfft / irfft:
    the same shift as the complex path to round-off (for even n the Nyquist
    mode keeps the real part of its phase, as `.real` does there). Extra
    memory: a few complex blocks per worker.
    """
    n = f.shape[dim]
    a, b, c = [d for d in range(f.dim()) if d != dim][:3]
    per = f.numel() // (f.shape[a] * f.shape[b] * f.shape[c])
    w = max(1, min(f.shape[c], block_elems // per))
    half = phase.narrow(dim, 0, n // 2 + 1)

    def cut(t, i, j, s, ww):
        if t.shape[a] != 1:
            t = t.narrow(a, i, 1)
        if t.shape[b] != 1:
            t = t.narrow(b, j, 1)
        if t.shape[c] != 1:
            t = t.narrow(c, s, ww)
        return t

    def one(task):
        i, j, s = task
        ww = min(w, f.shape[c] - s)
        blk = cut(f, i, j, s, ww)
        blk.copy_(torch.fft.irfft(torch.fft.rfft(blk, dim=dim)
                                  * cut(half, i, j, s, ww), n=n, dim=dim))

    tasks = [(i, j, s) for i in range(f.shape[a]) for j in range(f.shape[b])
             for s in range(0, f.shape[c], w)]
    with ThreadPoolExecutor(workers, initializer=_one_thread) as pool:
        list(pool.map(one, tasks))
    return f


def _phase_shift_x(f: torch.Tensor, kx: torch.Tensor, v: torch.Tensor,
                   dt: float) -> torch.Tensor:
    """f[Nx, Nv] <- f(x - v dt, v), exact spectral shift along x."""
    f_hat = torch.fft.fft(f, dim=0)
    phase = torch.exp(-1j * kx[:, None] * v[None, :] * dt)
    return torch.fft.ifft(f_hat * phase, dim=0).real


def _phase_shift_v(f: torch.Tensor, kv: torch.Tensor, e: torch.Tensor,
                   dt: float) -> torch.Tensor:
    """f[Nx, Nv] <- f(x, v - E(x) dt), exact spectral shift along v."""
    f_hat = torch.fft.fft(f, dim=1)
    phase = torch.exp(-1j * e[:, None] * kv[None, :] * dt)
    return torch.fft.ifft(f_hat * phase, dim=1).real


def solve_reference(problem: Problem, nx: int = 256, nv: int = 256,
                    dt: float = 1.0 / 64.0, save_times: list[float] | None = None,
                    device: torch.device | str = "cpu",
                    dtype: torch.dtype = torch.float64,
                    chunk_mib: float = 64.0,
                    observer=None) -> ReferenceSolution:
    """`observer(t, f)` (2D-2V only): called at every save time with the live
    state instead of storing the snapshots, so that a benchmark can reduce
    f on the fly and the solver's memory stays sizeof(f) + O(chunk)."""
    if problem.has_source:
        raise NotImplementedError("sources: use the BGK or 1D transport solvers")
    if problem.space_dim == 2:
        return _solve_reference_2d2v(problem, nx, nv, dt, save_times,
                                     device, dtype, chunk_mib, observer)
    if observer is not None:
        raise NotImplementedError("observer is implemented for 2D-2V only")
    assert problem.dim == 2, "reference solver covers phase-space problems"
    device = torch.device(device)
    length = problem.length
    x = uniform_grid(problem.x_lo, problem.x_hi, nx, device, dtype)
    # v treated as periodic on [v_lo, v_hi): omit endpoint for the FFT grid.
    v = uniform_grid(problem.v_lo, problem.v_hi, nv, device, dtype)
    v_len = problem.v_hi - problem.v_lo

    kx = 2.0 * torch.pi * torch.fft.fftfreq(nx, d=length / nx, device=device, dtype=dtype)
    kv = 2.0 * torch.pi * torch.fft.fftfreq(nv, d=v_len / nv, device=device, dtype=dtype)

    xx, vv = torch.meshgrid(x, v, indexing="ij")
    z = torch.stack([xx.reshape(-1), vv.reshape(-1)], dim=-1)
    f = problem.f0(z).reshape(nx, nv)

    dv = v_len / nv

    def field(f_now: torch.Tensor, t_now: float) -> torch.Tensor:
        if problem.has_field:
            rho = f_now.sum(dim=1) * dv
            return electric_field(rho, length)
        if problem.external_field is not None:
            tt = torch.full((nx,), t_now, device=device, dtype=dtype)
            return problem.external_field(tt, x.unsqueeze(-1)).reshape(nx)
        return torch.zeros(nx, device=device, dtype=dtype)

    if save_times is None:
        save_times = problem.plot_times or [problem.t_final]
    save_times = sorted(set([0.0] + [float(s) for s in save_times]))
    n_steps = max(1, round(problem.t_final / dt))
    dt = problem.t_final / n_steps
    save_steps = {round(s / dt): s for s in save_times}

    saved_f, saved_e, saved_t = [], [], []
    if 0 in save_steps:
        saved_f.append(f.clone()); saved_e.append(field(f, 0.0)); saved_t.append(0.0)

    with torch.no_grad():
        for step in range(1, n_steps + 1):
            f = _phase_shift_x(f, kx, v, 0.5 * dt)
            e = field(f, (step - 0.5) * dt)
            f = _phase_shift_v(f, kv, e, dt)
            f = _phase_shift_x(f, kx, v, 0.5 * dt)
            if step in save_steps:
                saved_f.append(f.clone())
                saved_e.append(field(f, step * dt))
                saved_t.append(step * dt)

    return ReferenceSolution(
        times=torch.tensor(saved_t, device=device, dtype=dtype),
        f=torch.stack(saved_f),
        x_grid=x, v_grid=v,
        e_grid=torch.stack(saved_e),
    )


def _solve_reference_2d2v(problem: Problem, nx: int, nv: int, dt: float,
                          save_times: list[float] | None,
                          device: torch.device | str,
                          dtype: torch.dtype,
                          chunk_mib: float = 64.0,
                          observer=None) -> ReferenceSolution:
    """2D-2V spectral semi-Lagrangian with a prescribed field:
    f[Nx, Ny, Nvx, Nvy].

    Same Strang splitting as 1D-1V, but every half-step is decomposed into
    separable single-axis exact FFT shifts applied in slabs (see the module
    docstring): the x- and y-drifts are independent translations of each
    other, as are the vx- and vy-kicks, so the decomposition is exact and only
    the memory profile changes. Peak memory is sizeof(f) + O(chunk_mib)
    instead of ~4x sizeof(f).
    """
    device = torch.device(device)
    length = problem.length
    x = uniform_grid(problem.x_lo, problem.x_hi, nx, device, dtype)
    v = uniform_grid(problem.v_lo, problem.v_hi, nv, device, dtype)
    v_len = problem.v_hi - problem.v_lo

    kx = 2.0 * torch.pi * torch.fft.fftfreq(nx, d=length / nx, device=device, dtype=dtype)
    kv = 2.0 * torch.pi * torch.fft.fftfreq(nv, d=v_len / nv, device=device, dtype=dtype)

    # Slab budget: a shift holds ~2 complex buffers (spectrum + product) per
    # element, i.e. 4 reals' worth of bytes.
    bytes_per_elem = 4 * (torch.finfo(dtype).bits // 8)
    chunk_elems = max(1, int(chunk_mib * 2 ** 20 / bytes_per_elem))

    # f0 on the 4D mesh, built slab-by-slab: the full cartesian [n^4, 4] point
    # list would itself cost 4x the state.
    f = torch.empty((nx, nx, nv, nv), device=device, dtype=dtype)
    step_x = _slab_width(5 * nx * nv * nv, chunk_elems)  # 4 mesh axes + stack
    for s in range(0, nx, step_x):
        w = min(step_x, nx - s)
        mesh = torch.meshgrid(x[s:s + w], x, v, v, indexing="ij")
        z = torch.stack([m.reshape(-1) for m in mesh], dim=-1)
        f[s:s + w] = problem.f0(z).reshape(w, nx, nv, nv)
        del mesh, z

    if problem.has_field:
        raise NotImplementedError("2D-2V: prescribed fields only")
    x_mesh = torch.stack([m.reshape(-1) for m in
                          torch.meshgrid(x, x, indexing="ij")], dim=-1)

    def drift(f_now: torch.Tensor, step: float) -> torch.Tensor:
        # x <- x - vx*step (fft dim 0, phase on (kx, vx)); then y likewise.
        ph_x = torch.exp(-1j * kx.view(nx, 1, 1, 1) * v.view(1, 1, nv, 1) * step)
        _shift_axis(f_now, 0, ph_x, chunk_dim=1, chunk_elems=chunk_elems)
        ph_y = torch.exp(-1j * kx.view(1, nx, 1, 1) * v.view(1, 1, 1, nv) * step)
        _shift_axis(f_now, 1, ph_y, chunk_dim=0, chunk_elems=chunk_elems)
        return f_now

    def field(f_now: torch.Tensor, t_now: float) -> torch.Tensor:
        if problem.external_field is not None:
            tt = torch.full((nx * nx,), t_now, device=device, dtype=dtype)
            e = problem.external_field(tt, x_mesh)
            return torch.stack([e[:, 0].view(nx, nx), e[:, 1].view(nx, nx)])
        return torch.zeros(2, nx, nx, device=device, dtype=dtype)

    def kick(f_now: torch.Tensor, e: torch.Tensor, step: float) -> torch.Tensor:
        # vx <- vx - Ex(x,y)*step (fft dim 2, phase on (x, y, kvx)); then vy.
        ph_vx = torch.exp(-1j * e[0].view(nx, nx, 1, 1)
                          * kv.view(1, 1, nv, 1) * step)
        _shift_axis(f_now, 2, ph_vx, chunk_dim=0, chunk_elems=chunk_elems)
        del ph_vx
        ph_vy = torch.exp(-1j * e[1].view(nx, nx, 1, 1)
                          * kv.view(1, 1, 1, nv) * step)
        _shift_axis(f_now, 3, ph_vy, chunk_dim=0, chunk_elems=chunk_elems)
        return f_now

    if save_times is None:
        save_times = problem.plot_times or [problem.t_final]
    save_times = sorted(set([0.0] + [float(s) for s in save_times]))
    n_steps = max(1, round(problem.t_final / dt))
    dt = problem.t_final / n_steps
    save_steps = {round(s / dt): s for s in save_times}

    # Snapshots are written into a preallocated buffer rather than collected in
    # a list and stacked: at these sizes the stack would transiently double the
    # snapshot memory (n=96, 2 saves: 1.3 GB extra).
    steps_to_save = sorted(save_steps)
    # With an observer nothing 4D is stored besides f itself.
    out_f = torch.empty((0 if observer is not None else len(steps_to_save),
                         nx, nx, nv, nv), device=device, dtype=dtype)
    saved_e, saved_t = [], []

    def record(slot: int, t_now: float) -> None:
        if observer is not None:
            observer(t_now, f)
        else:
            out_f[slot].copy_(f)
        saved_e.append(field(f, t_now))
        saved_t.append(t_now)

    with torch.no_grad():
        if steps_to_save and steps_to_save[0] == 0:
            record(0, 0.0)
        for step in range(1, n_steps + 1):
            f = drift(f, 0.5 * dt)
            e = field(f, (step - 0.5) * dt)
            f = kick(f, e, dt)
            f = drift(f, 0.5 * dt)
            if step in save_steps:
                record(len(saved_t), step * dt)

    return ReferenceSolution(
        times=torch.tensor(saved_t, device=device, dtype=dtype),
        f=out_f,
        x_grid=x, v_grid=v,
        e_grid=torch.stack(saved_e),
    )
