"""Field of plane waves in d = 2, 4, 6: scoring of every method at the same
off-grid points.

Error metric: relative L2 error of f over the box, ||f_h - f|| / ||f||, with
the reference f = f0(trace_back) (backward characteristics, RK4, float64).
The support of f is a small fraction of the box, so the integral is
estimated by mixture importance sampling. The points are drawn from
(a) the support, by pushing samples of a widened f0 forward along the exact
characteristics (the flow preserves volume, so their density
p_t(z) = p_0(Psi(t, z)) is known), (b) the bounding box of the support and
(c) the whole box. Each squared error is weighted by 1 / p_mix(z). The
estimator is unbiased for the box integral and its weights are bounded, so an
error left off the support is counted. No point is a grid node.

The full-grid solver is evaluated at the points through its trigonometric
interpolant (a type-2 non-uniform FFT, `TrigInterp`).
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from ..device import pick_device
from ..problems import make_problem
from ..solvers.characteristics import trace_back, trace_forward
from ..training.trainer import load_checkpoint

F64 = torch.float64
CENTER, SIGMA = (0.0, 1.2), 0.3          # the Gaussian of `pendulum`, per (x_i, v_i)
MIX = (0.5, 0.3, 0.2)                    # support push-forward | bounding box | box
WIDEN = math.sqrt(2.0)                   # support samples ~ f0^(1/2)
EPS, OMEGA3, T_FINAL = 0.8, 1.0, 15.0    # the family of the paper
GPU_BYTES = 48 * 2 ** 30                 # memory of the GPU of the grid solver

# grid sweeps: N per coordinate and time step of the full-grid solver
GRID_NS = {2: [32, 64, 128, 256, 512], 4: [16, 24, 32, 48, 64, 96, 128, 192, 256],
           6: [8, 12, 16, 20, 24, 32, 40]}
GRID_DT = {2: 1.0 / 64.0, 4: 0.0625, 6: 0.0625}


def problem_of(dim: int, eps: float = EPS, omega3: float = OMEGA3,
               t_final: float = T_FINAL):
    if dim == 2:          # the single-wave member of the family: the pendulum
        return make_problem("pendulum", center=CENTER, sigma=SIGMA, t_final=t_final)
    return make_problem(f"multiwave_{dim // 2}d", eps=eps, omega3=omega3,
                        t_final=t_final, center=CENTER, sigma=SIGMA)


def steps_for(t: float, per_unit: int = 40) -> int:
    """RK4 steps for a trace over [0, t] (dt = 1/per_unit)."""
    return max(40, int(math.ceil(per_unit * t)))


def blob_samples(problem, n, widen, gen, device):
    """z0 ~ N(center, (widen sigma)^2) per axis: density ~ f0^(1/widen^2)."""
    s = problem.space_dim
    mu = torch.tensor([CENTER[0]] * s + [CENTER[1]] * s, dtype=F64)
    z0 = mu + widen * SIGMA * torch.randn(n, 2 * s, generator=gen, dtype=F64)
    return z0.to(device)


def blob_density(problem, z0, widen):
    """Density of `blob_samples` at z0 (x wrapped like f0)."""
    s = problem.space_dim
    sw = widen * SIGMA
    x = torch.remainder(z0[:, :s] + math.pi, 2 * math.pi) - math.pi
    r2 = (x - CENTER[0]).pow(2).sum(-1) + (z0[:, s:] - CENTER[1]).pow(2).sum(-1)
    return torch.exp(-0.5 * r2 / sw ** 2) / (2 * math.pi * sw ** 2) ** s


def chunked(fn, *tensors, size=1 << 20):
    outs = [fn(*[q[i:i + size] for q in tensors])
            for i in range(0, len(tensors[0]), size)]
    if isinstance(outs[0], tuple):
        return tuple(torch.cat([o[j] for o in outs]) for j in range(len(outs[0])))
    return torch.cat(outs)


def truth_f(problem, t: float, z, per_unit=40):
    """(f, z0) by backward characteristics at a single time t."""
    if t <= 0:
        return problem.f0(z), z

    def one(zc):
        tt = torch.full((len(zc),), t, dtype=F64, device=zc.device)
        z0, _ = trace_back(problem, tt, zc, n_steps=steps_for(t, per_unit))
        return problem.f0(z0), z0
    return chunked(one, z)


# ---------------------------------------------------------------------------
# evaluation points (shared by every method) and the error estimator
# ---------------------------------------------------------------------------

def eval_times(T: float, n: int = 40):
    return [round(float(t), 9) for t in np.linspace(0.0, T, n + 1)[1:]]


def main_times(T: float):
    return [0.25 * T, 0.5 * T, 0.75 * T, T]


def draw_points(problem, t: float, n: int, gen, device):
    """Mixture sample at time t: points z, reference f, mixture density p,
    flag of the support component."""
    lo = torch.tensor(problem.domain_lo(), dtype=F64, device=device)
    hi = torch.tensor(problem.domain_hi(), dtype=F64, device=device)
    n_a = int(round(MIX[0] * n))
    n_b = int(round(MIX[1] * n))
    n_c = n - n_a - n_b
    z0 = blob_samples(problem, n_a, WIDEN, gen, device)
    tt = torch.full((n_a,), t, dtype=F64, device=device)
    za = trace_forward(problem, tt, z0, n_steps=steps_for(t))
    s = problem.space_dim
    za[:, :s] = torch.remainder(za[:, :s] - lo[:s], hi[:s] - lo[:s]) + lo[:s]
    # bounding box of the support (padded, clipped to the domain)
    b_lo = torch.maximum(za.min(0).values - 0.3, lo)
    b_hi = torch.minimum(za.max(0).values + 0.3, hi)
    zb = b_lo + (b_hi - b_lo) * torch.rand(n_b, 2 * s, generator=gen,
                                           dtype=F64).to(device)
    zc = lo + (hi - lo) * torch.rand(n_c, 2 * s, generator=gen,
                                     dtype=F64).to(device)
    z = torch.cat([za, zb, zc])
    flag = torch.cat([torch.ones(n_a), torch.zeros(n_b + n_c)]).bool().to(device)
    f, zfoot = truth_f(problem, t, z)
    in_b = ((z >= b_lo) & (z <= b_hi)).all(-1).to(F64)
    in_box = ((z >= lo) & (z <= hi)).all(-1)
    p = MIX[0] * blob_density(problem, zfoot, WIDEN) \
        + MIX[1] * in_b / float((b_hi - b_lo).prod()) \
        + MIX[2] / float((hi - lo).prod())
    perm = torch.randperm(n, generator=gen).to(device)     # iid order (batch means)
    keep = in_box[perm]
    perm = perm[keep]
    return {"t": t, "z": z[perm].cpu(), "f": f[perm].cpu(), "p": p[perm].cpu(),
            "supp": flag[perm].cpu(), "n_drawn": n,
            "n_outside_box": int((~in_box).sum()),
            "bbox": [b_lo.tolist(), b_hi.tolist()]}


def points_path(out_dir: Path, dim: int) -> Path:
    return Path(out_dir) / f"points_d{dim}.pt"


def make_points(dim: int, out_dir: Path, device=None, n_points: int = 1 << 18,
                seed: int = 0, verbose: bool = True) -> Path:
    """Draw the 2^18 scoring points at each of the 40 times (once per d)."""
    path = points_path(out_dir, dim)
    if path.exists():
        return path
    device = pick_device(device)
    problem = problem_of(dim)
    gen = torch.Generator().manual_seed(seed)
    sets = []
    exact_norm2 = (math.pi * SIGMA ** 2) ** problem.space_dim   # int f0^2 dz
    for t in eval_times(problem.t_final):
        d = draw_points(problem, t, n_points, gen, device)
        d["norm2_est"] = float((d["f"].pow(2) / d["p"]).sum() / d["n_drawn"])
        sets.append(d)
        if verbose:
            print(f"t={t:6.3f}  kept {len(d['z'])}/{n_points}  "
                  f"int f^2 est/exact = {d['norm2_est'] / exact_norm2:.4f}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"dim": dim, "T": problem.t_final, "sets": sets,
                "exact_norm2": exact_norm2, "mix": MIX, "widen": WIDEN}, tmp)
    tmp.replace(path)
    return path


def load_points(dim: int, out_dir: Path, device=None):
    return torch.load(make_points(dim, out_dir, device), weights_only=False)


def error_metrics(f_num, d, n_batches: int = 16):
    """Importance-sampled relative L2 error over the box, its batch-means
    standard error and the unweighted ratio on the support points."""
    f_num = f_num.double().cpu()
    f, p, supp = d["f"], d["p"], d["supp"]
    e2 = (f_num - f).pow(2) / p
    n2 = f.pow(2) / p
    rel = math.sqrt(float(e2.sum() / n2.sum()))
    m = len(f) // n_batches
    rb = torch.stack([(e2[i * m:(i + 1) * m].sum() / n2[i * m:(i + 1) * m].sum()).sqrt()
                      for i in range(n_batches)])
    return {"rel_l2": rel, "rel_l2_se": float(rb.std() / math.sqrt(n_batches)),
            "rel_supp": math.sqrt(float((f_num - f)[supp].pow(2).sum()
                                        / f[supp].pow(2).sum())),
            # share of the squared error where the reference is ~ 0
            "err_off_support": float(e2[f < 1e-3].sum() / e2.sum().clamp_min(1e-300))}


def crossing_time(ts, rel, level=0.05):
    """First time the error series exceeds `level` (linear interpolation)."""
    prev_t, prev_r = 0.0, 0.0
    for t, r in zip(ts, rel):
        if r > level:
            return prev_t + (level - prev_r) * (t - prev_t) / max(r - prev_r, 1e-30)
        prev_t, prev_r = t, r
    return None


@torch.no_grad()
def evaluate_run(run_dir: str | Path, points_dir: Path, device=None) -> dict:
    """Error of a trained run at the shared points; writes eval_multiwave.json
    (and eval/metrics.json, eval/series.csv for d = 4, 6)."""
    device = pick_device(device)
    run_dir = Path(run_dir)
    model, problem, f_fn, cfg = load_checkpoint(run_dir, device=device)
    pts = load_points(problem.dim, points_dir, device)
    dt_ = next(model.parameters()).dtype
    series = []
    for d in pts["sets"]:
        z = d["z"].to(device, dt_)
        tt = torch.full((len(z),), d["t"], device=device, dtype=dt_)
        fm = chunked(lambda t_, z_: f_fn(t_, z_), tt, z, size=1 << 17)
        series.append({"t": d["t"], **error_metrics(fm, d)})
    ts = [r["t"] for r in series]
    rel = [r["rel_l2"] for r in series]
    out = {"model": cfg.model, "windows": cfg.windows, "iters": cfg.iters,
           "n_params": sum(q.numel() for q in model.parameters()),
           "dim": problem.dim, "T": problem.t_final,
           "series": series, "t_cross_5pct": crossing_time(ts, rel, 0.05),
           "t_cross_10pct": crossing_time(ts, rel, 0.10)}
    out["param_bytes"] = out["n_params"] * 4
    tj = run_dir / "train_time.json"
    if tj.exists():
        tr = json.loads(tj.read_text())
        out["train_seconds"] = tr.get("seconds")
        out["train_peak_bytes"] = tr.get("peak_cuda_bytes")
    (run_dir / "eval_multiwave.json").write_text(json.dumps(out, indent=1))
    if problem.name.startswith("multiwave"):
        ev = run_dir / "eval"
        ev.mkdir(exist_ok=True)
        m = {"problem": problem.name, "family": "multiwave",
             "model": cfg.model, "residual": cfg.residual, "iters": cfg.iters,
             "final_rel_l2": rel[-1], "final_rel_l2_se": series[-1]["rel_l2_se"],
             "max_rel_l2": max(rel), "mean_rel_l2": sum(rel) / len(rel),
             "t_cross_5pct": out["t_cross_5pct"], "t_cross_10pct": out["t_cross_10pct"],
             "n_params": out["n_params"]}
        if out.get("train_seconds") is not None:
            m["train_seconds"] = out["train_seconds"]
        (ev / "metrics.json").write_text(json.dumps(m, indent=1))
        with open(ev / "series.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "rel_l2", "rel_l2_se", "rel_supp"])
            for r in series:
                w.writerow([r["t"], r["rel_l2"], r["rel_l2_se"], r["rel_supp"]])
    return out


# ---------------------------------------------------------------------------
# full-grid solver; its trigonometric interpolant at scattered points
# ---------------------------------------------------------------------------

def _es_kernel(x, beta):
    """'Exponential of semicircle' window (Barnett et al., FINUFFT), |x| <= 1."""
    return torch.exp(beta * (torch.sqrt((1.0 - x * x).clamp_min(0.0)) - 1.0)) \
        * (x.abs() <= 1.0)


class TrigInterp:
    """Trigonometric interpolant of periodic grid data f[n0, ..., n_{d-1}] at
    scattered points: a type-2 non-uniform FFT (deconvolve, zero-pad the
    spectrum to an oversampled grid, interpolate with a compact window).
    Per-axis real transforms with a halved Nyquist mode, i.e. the interpolant
    that the FFT shifts of the solver use. Any number of axes.
    """

    def __init__(self, f, sigma: float = 2.0, width: int = 8,
                 slab_elems: int = 1 << 26):
        self.w = width
        self.beta = 0.97 * math.pi * width * (1.0 - 0.5 / sigma)
        dev, dt_ = f.device, f.dtype
        nd = f.dim()
        xq, wq = np.polynomial.legendre.leggauss(96)
        xq = torch.tensor(xq, dtype=F64)
        wq = torch.tensor(wq, dtype=F64)
        ker = _es_kernel(xq, self.beta)
        g = f
        self.M = []
        for ax in range(nd):
            n = g.shape[ax]
            m = 2 * int(math.ceil(sigma * n / 2.0))
            self.M.append(m)
            k = torch.arange(n // 2 + 1, dtype=F64)
            psi_hat = 0.5 * width * (wq * ker * torch.cos(
                math.pi * width * k[:, None] * xq[None, :] / m)).sum(-1)
            fac = (m / n) / psi_hat                # c_k / psi_hat, times M (irfft)
            if n % 2 == 0:
                fac[-1] *= 0.5                     # Nyquist: c cos(n theta / 2)
            shp = [1] * nd
            shp[ax] = n // 2 + 1
            fac = fac.to(dev, dt_).view(shp)
            out_shape = list(g.shape)
            out_shape[ax] = m
            out = torch.empty(out_shape, dtype=dt_, device=dev)
            cd = 1 if ax == 0 else 0               # slab axis != transform axis
            step = max(1, slab_elems // max(1, out.numel() // out.shape[cd]))
            for s0 in range(0, g.shape[cd], step):
                blk = g.narrow(cd, s0, min(step, g.shape[cd] - s0))
                spec = torch.fft.rfft(blk, dim=ax) * fac
                out.narrow(cd, s0, blk.shape[cd]).copy_(
                    torch.fft.irfft(spec, n=m, dim=ax))
                del spec
            g = out
        self.b = g

    def __call__(self, u, chunk: int | None = None):
        """u [P, d]: coordinates in [0, 1) per axis (periodic). Returns [P]."""
        w, b = self.w, self.b
        M = self.M
        nd = len(M)
        if chunk is None:                   # ~2^27 window values per chunk
            chunk = max(1, min(4096, (1 << 27) // w ** nd))
        flat = b.reshape(-1)
        j = torch.arange(w, device=b.device)
        out = torch.empty(len(u), dtype=b.dtype, device=b.device)
        for s0 in range(0, len(u), chunk):
            uc = u[s0:s0 + chunk].to(b.device, F64)
            pc_ = len(uc)
            lin = torch.zeros(pc_, dtype=torch.long, device=b.device)
            wts = []
            for ax in range(nd):
                pos = uc[:, ax] * M[ax]
                i0 = torch.floor(pos - 0.5 * w).long() + 1
                ii = i0[:, None] + j[None, :]                       # [p, w]
                x = (pos[:, None] - ii.to(F64)) / (0.5 * w)
                wts.append(_es_kernel(x, self.beta).to(b.dtype))
                idx = torch.remainder(ii, M[ax])
                lin = lin.unsqueeze(-1) * M[ax] + idx.view(pc_, *([1] * ax), w)
            vals = flat[lin.reshape(-1)].view(lin.shape)
            del lin
            for ax in range(nd - 1, -1, -1):        # contract the last axis
                vals = (vals * wts[ax].view(pc_, *([1] * ax), w)).sum(-1)
            out[s0:s0 + chunk] = vals
            del vals
        return out


def interp_plan(dim: int, n: int):
    """(oversampling, window width, dtype, max points) of the scattered-point
    evaluation of an n^dim grid. d <= 4: about 1e-7 accurate. d = 6: the
    oversampled array has (sigma n)^6 entries, so the window is shorter
    (relative accuracy about 1e-4, against errors above 1e-2), single
    precision from n = 32 on, and the first 2^16 points at n >= 40 (the
    points are in iid order: any prefix is an unbiased sample)."""
    if dim <= 4:
        sw = (2.0, 8) if n <= 96 else (1.5, 10) if n <= 128 else (1.25, 12)
        return (*sw, F64, None)
    if n <= 16:
        return 2.0, 6, F64, None
    if n <= 24:
        return 1.5, 8, F64, None
    if n <= 32:
        return 1.25, 8, torch.float32, None
    return 1.25, 8, torch.float32, 1 << 16


def grid_path(out_dir: Path, dim: int, tag: str = "") -> Path:
    return Path(out_dir) / (f"grid_d{dim}" + (f"_{tag}" if tag else "") + ".json")


def run_grid(dim: int, ns, out_dir: Path, device=None, dt: float | None = None,
             dtype=torch.float64, chunk_mib: float = 256.0,
             eval_gpu_gib: float = 40.0, tag: str = "", force: bool = False) -> Path:
    """Full-grid spectral semi-Lagrangian solver at each N of `ns`: stepping
    time, peak memory and the error of its interpolant at the shared points.
    Rows are merged into out_dir/grid_d<dim>[_tag].json."""
    from ..solvers.semi_lagrangian import solve_reference
    device = pick_device(device)
    dt = dt or GRID_DT[dim]
    problem = problem_of(dim)
    pts = load_points(dim, out_dir, device)
    T = problem.t_final
    lo = torch.tensor(problem.domain_lo(), dtype=F64)
    hi = torch.tensor(problem.domain_hi(), dtype=F64)
    cuda = device.type == "cuda"
    path = grid_path(out_dir, dim, tag)
    big = {2: 1 << 30, 4: 128, 6: 32}[dim]      # above: only the four main times
    for n in ns:
        old = {r["n"]: r for r in (json.loads(path.read_text())
                                    if path.exists() else [])}
        if n in old and old[n].get("status") == "ok" and not force:
            print(f"n = {n}: already in {path.name}", flush=True)
            continue
        # eight observation times; the four main times on the big grids, and
        # on the CPU beyond the largest GPU grid the final time only
        obs_times = [0.125 * T * i for i in range(1, 9)] if n <= big \
            else main_times(T) if n <= 40 or dim < 6 else [T]
        sets = {round(t, 6): min(pts["sets"], key=lambda q: abs(q["t"] - t))
                for t in obs_times}
        series, obs_s, peak = [], [0.0], [0]

        def score(t, f):
            """Error of the grid's interpolant at the shared points; its time
            and memory are excluded from those of the solver."""
            if t <= 0:
                return
            if cuda:
                torch.cuda.synchronize()
                peak[0] = max(peak[0], torch.cuda.max_memory_allocated())
            t0 = time.perf_counter()
            sigma, w, idt, pmax = interp_plan(dim, n)
            m = 2 * math.ceil(sigma * n / 2)
            isz = torch.finfo(idt).bits // 8
            # the last two stages of the oversampling coexist, next to the
            # solver's state and a copy of it in the interpolation dtype
            need = 2.6 * m ** dim * isz + f.numel() * (f.element_size() + isz)
            ev_dev = device if (cuda and need < eval_gpu_gib * 2 ** 30) \
                else torch.device("cpu")
            if ev_dev.type == "cpu":
                # shared machine: start when the oversampled array fits in the
                # memory available now (poll for up to 12 hours)
                for _ in range(144):
                    avail = int(next(ln for ln in open("/proc/meminfo")
                                     if ln.startswith("MemAvailable")).split()[1]) * 1024
                    if avail > 1.3 * need:
                        break
                    print(f"n = {n}: scoring needs {need / 2 ** 30:.0f} GiB, "
                          f"{avail / 2 ** 30:.0f} available; waiting", flush=True)
                    time.sleep(300)
            try:
                ti = TrigInterp(f.to(ev_dev, idt), sigma, w)
            except torch.OutOfMemoryError:      # scoring only: retry on the CPU
                torch.cuda.empty_cache()
                ev_dev = torch.device("cpu")
                ti = TrigInterp(f.to(ev_dev, idt), sigma, w)
            d = sets[round(t, 6)]
            if pmax is not None and len(d["z"]) > pmax:
                d = {k: (v[:pmax] if torch.is_tensor(v) else v) for k, v in d.items()}
            fn = ti((d["z"] - lo) / (hi - lo))
            series.append({"t": d["t"], **error_metrics(fn, d),
                           "n_points": len(d["z"]),
                           "min_f": float(f.min()), "eval_device": ev_dev.type})
            del ti, fn
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            obs_s[0] += time.perf_counter() - t0

        row = {"n": n, "dim": dim, "dtype": str(dtype).replace("torch.", ""),
               "dt": dt, "chunk_mib": chunk_mib, "device": device.type,
               "cpu_workers": int(os.environ.get("SLPINN_CPU_WORKERS", "1")),
               "f_bytes": n ** dim * torch.finfo(dtype).bits // 8}
        try:
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            if dim == 6:
                from ..solvers.sl_3d3v import solve_3d3v
                sol = solve_3d3v(problem, n, dt=dt, save_times=obs_times,
                                 device=device, dtype=dtype, chunk_mib=chunk_mib,
                                 observer=lambda t, f, ctx: score(t, f))
                row["peak_bytes"] = sol.peak_bytes      # observer excluded
                row["seconds"] = sol.seconds
                del sol
            elif dim == 4:
                solve_reference(problem, nx=n, nv=n, dt=dt, save_times=obs_times,
                                device=device, dtype=dtype, chunk_mib=chunk_mib,
                                observer=score)
                if cuda:
                    torch.cuda.synchronize()
                    row["peak_bytes"] = max(peak[0], torch.cuda.max_memory_allocated())
                row["seconds"] = time.perf_counter() - t0 - obs_s[0]
            else:       # 1D-1V: the solver returns the snapshots
                sol = solve_reference(problem, nx=n, nv=n, dt=dt,
                                      save_times=obs_times, device=device, dtype=dtype)
                if cuda:
                    torch.cuda.synchronize()
                    row["peak_bytes"] = torch.cuda.max_memory_allocated()
                row["seconds"] = time.perf_counter() - t0
                for t, f in zip(sol.times, sol.f):
                    score(float(t), f)
                del sol
            row["status"] = "ok"
        except torch.OutOfMemoryError as exc:
            row["status"] = "oom"
            row["error"] = str(exc)[:200]
        if cuda:
            torch.cuda.empty_cache()
        row["series"] = series
        old = {r["n"]: r for r in (json.loads(path.read_text())
                                    if path.exists() else [])}
        old[n] = row
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([old[k] for k in sorted(old)], indent=1))
        at_T = [r for r in series if abs(r["t"] - T) < 1e-6]
        print(f"n = {n}: {row['status']}, {row.get('seconds', 0):.1f} s, peak "
              f"{row.get('peak_bytes', 0) / 2 ** 30:.2f} GiB"
              + (f", error at T {at_T[0]['rel_l2']:.4f}" if at_T else ""), flush=True)
    return path


# ---------------------------------------------------------------------------
# the comparison over the three dimensions
# ---------------------------------------------------------------------------

def scan(out_dir: Path, runs: dict) -> dict:
    """Per dimension d: the grid rows (error at T of the interpolant, peak
    memory, stepping time; the CPU rows of grid_d<d>_cpu.json for the N that
    were not run on the GPU) and the SL-PINN / PINN runs, every method scored
    at the same points. `runs` maps d -> {"SL-PINN": [run dirs], "PINN": [...]}.
    Written to out_dir/scan.json."""
    out = {}
    for d in (2, 4, 6):
        rows = json.loads(grid_path(out_dir, d).read_text()) \
            if grid_path(out_dir, d).exists() else []
        cp = grid_path(out_dir, d, "cpu")
        have = {r["n"] for r in rows if r.get("status") == "ok"}
        cpu_rows = [r | {"device": "cpu"} for r in
                    (json.loads(cp.read_text()) if cp.exists() else [])
                    if r["n"] not in have]
        T = T_FINAL
        grid = []
        for r in rows + cpu_rows:
            at_T = [q for q in r.get("series", []) if abs(q["t"] - T) < 1e-6]
            if r.get("status") == "ok" and at_T:
                grid.append({"n": r["n"], "mem": r["peak_bytes"], "state": r["f_bytes"],
                             "device": r.get("device", "cuda"),
                             "seconds": r["seconds"], "err_T": at_T[0]["rel_l2"],
                             "se": at_T[0]["rel_l2_se"],
                             "series": [(q["t"], q["rel_l2"], q["rel_l2_se"])
                                        for q in r["series"]]})
        methods = {}
        for name, dirs in runs.get(d, {}).items():
            lst = []
            for seed, rd in enumerate(dirs):
                ep = Path(rd) / "eval_multiwave.json"
                if not ep.exists():
                    continue
                m = json.loads(ep.read_text())
                rel = [q["rel_l2"] for q in m["series"]]
                lst.append({"seed": seed, "err_T": rel[-1],
                            "err_mean": sum(rel) / len(rel),
                            "mem": m.get("train_peak_bytes"),
                            "seconds": m.get("train_seconds"),
                            "params": m.get("n_params"), "windows": m.get("windows"),
                            "t_cross_5pct": m.get("t_cross_5pct"),
                            "series": [(q["t"], q["rel_l2"]) for q in m["series"]]})
            if lst:
                methods[name] = lst
        if grid or methods:
            out[d] = {"T": T, "problem": problem_of(d).name,
                      "grid": sorted(grid, key=lambda q: q["n"]), "methods": methods}
    (Path(out_dir) / "scan.json").write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------
# d = 6: slices through the solution and kinetic energy
# ---------------------------------------------------------------------------

@torch.no_grad()
def d6_figure_data(sl_runs, pinn_runs, points_dir: Path, cache: Path,
                   n: int = 257, n_samples: int = 1 << 16, n_times: int = 61,
                   device=None, refresh: bool = False) -> dict:
    """Data of the d = 6 figure, cached in `cache` (.npz).

    Slices: reference (backward characteristics) and first-seed SL-PINN on
    the plane (x_1, v_1) through the image of the centre of f_0, at T/4,
    T/2, 3T/4 and T.

    Kinetic energy K(t) = int |v|^2 / 2 f dz / int f_0 dz. Reference: samples
    of f_0 moved by the exact flow. SL-PINN: the same samples moved by the
    inverse of the learned map, which are exact samples of f_theta because
    the map preserves volume. PINN: importance sampling at the shared scoring
    points (the same estimator applied to the reference is stored as a check).
    Needs the checkpoints of every seed; `refresh` recomputes the cache.
    """
    cache = Path(cache)
    if cache.exists() and not refresh:
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    device = pick_device(device)
    out = {}
    model, problem, f_fn, _ = load_checkpoint(sl_runs[0], device=device)
    dt_ = next(model.parameters()).dtype
    s_, T = problem.space_dim, problem.t_final
    c0 = torch.tensor([[CENTER[0]] * s_ + [CENTER[1]] * s_],
                      dtype=F64, device=device)
    x = torch.linspace(problem.x_lo, problem.x_hi, n, dtype=F64, device=device)
    v = torch.linspace(problem.v_lo, problem.v_hi, n, dtype=F64, device=device)
    ref, mod, cen = [], [], []
    slice_times = [0.25 * T, 0.5 * T, 0.75 * T, T]
    for t in slice_times:
        tt = torch.full((1,), t, dtype=F64, device=device)
        c = trace_forward(problem, tt, c0, n_steps=steps_for(t))[0]
        z = c.repeat(n * n, 1)
        z[:, 0] = x.repeat_interleave(n)
        z[:, s_] = v.repeat(n)
        r, _ = truth_f(problem, t, z)
        fm = chunked(lambda zz: f_fn(torch.full((len(zz),), t, device=device,
                                                dtype=dt_), zz.to(dt_)),
                     z, size=1 << 15)
        ref.append(r.reshape(n, n).cpu().numpy())
        mod.append(fm.double().reshape(n, n).cpu().numpy())
        cen.append(c.cpu().numpy())
    out.update(slice_t=np.array(slice_times), slice_ref=np.array(ref),
               slice_model=np.array(mod), slice_centre=np.array(cen),
               x=x.cpu().numpy(), v=v.cpu().numpy())

    # kinetic energy from samples of f_0 (the same samples for every method)
    gen = torch.Generator().manual_seed(0)
    z0 = blob_samples(problem, n_samples, 1.0, gen, device)
    times = np.linspace(0.0, T, n_times)

    def kin(z):
        return float(0.5 * z[:, s_:].double().pow(2).sum(1).mean())

    k_ref = [kin(z0)]
    for t in times[1:]:
        tt = torch.full((n_samples,), float(t), dtype=F64, device=device)
        k_ref.append(kin(trace_forward(problem, tt, z0, n_steps=steps_for(float(t)))))
    k_sl = []
    for rd in sl_runs:
        m, *_ = load_checkpoint(rd, device=device)
        row = [kin(z0)]
        for t in times[1:]:
            tt = torch.full((n_samples,), float(t), dtype=dt_, device=device)
            row.append(kin(chunked(lambda a, b: m.inverse(a, b), tt, z0.to(dt_),
                                   size=1 << 15)))
        k_sl.append(row)
    out.update(kin_t=times, kin_ref=np.array(k_ref), kin_sl=np.array(k_sl))

    # PINN: importance sampling at the shared scoring points
    pts = load_points(problem.dim, points_dir, device)["sets"]
    k_pinn, k_is, t_is = [], [], [q["t"] for q in pts]
    for q in pts:
        w = 0.5 * q["z"][:, s_:].pow(2).sum(1) / q["p"]
        k_is.append(float((w * q["f"]).sum() / (q["f"] / q["p"]).sum()))
    for rd in pinn_runs:
        _, _, fp, _ = load_checkpoint(rd, device=device)
        row = []
        for q in pts:
            zz = q["z"].to(device)
            fn = chunked(lambda a: fp(torch.full((len(a),), q["t"], device=device,
                                                 dtype=dt_), a.to(dt_)),
                         zz, size=1 << 16).double().cpu()
            w = 0.5 * q["z"][:, s_:].pow(2).sum(1) / q["p"]
            row.append(float((w * fn).sum() / (q["f"] / q["p"]).sum()))
        k_pinn.append(row)
    out.update(kin_t_is=np.array(t_is), kin_ref_is=np.array(k_is),
               kin_pinn=np.array(k_pinn))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out
