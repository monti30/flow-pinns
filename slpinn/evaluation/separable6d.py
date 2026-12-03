"""Separable 3D3V pendulum (the control of the high-dimension section).

With eps = 0 the six-dimensional problem is separable: its solution is the
product of three solutions of the pendulum problem, each computed on a
1024^2 grid (spectral semi-Lagrangian, dt = 1/128), which gives a pointwise
reference everywhere.

Networks: relative L2 error over the box at 2^21 scrambled Sobol points.
Full grid: the trigonometric interpolant of the grid data evaluated at points
shifted from the nodes by a fixed irrational fraction of the cell in every
axis (`solvers.sl_3d3v.stagger_inplace`), at the final time.
"""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from ..problems import make_problem
from ..training.trainer import load_checkpoint

DT = 0.0625                     # time step of the full-grid solver
GRID_NS = [8, 12, 16, 20, 24, 32, 40]


def eval_times(problem):
    return [round(float(t), 9) for t in np.linspace(0.0, problem.t_final, 41)]


class PendulumTruth:
    """f = prod_i g(t, x_i, v_i), g the pendulum solution at 1024^2, bilinear
    interpolation in (x_i, v_i). The 1D solutions are cached in `cache`."""

    def __init__(self, problem3d, device, cache: Path):
        times = eval_times(problem3d)
        cache = Path(cache)
        blob = torch.load(cache, weights_only=False) if cache.exists() else {}
        if blob.get("times") != times:
            from ..solvers.semi_lagrangian import solve_reference
            p1 = make_problem("pendulum", t_final=problem3d.t_final)
            ref = solve_reference(p1, nx=1024, nv=1024, dt=1 / 128,
                                  save_times=times, device=device)
            blob = {"times": times, "f": ref.f.cpu(), "x": ref.x_grid.cpu(),
                    "v": ref.v_grid.cpu()}
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(blob, cache)
        self.times = blob["times"]
        self.g = blob["f"].double().to(device)
        self.xlo, self.L = problem3d.x_lo, problem3d.length
        self.vlo, self.Lv = problem3d.v_lo, problem3d.v_hi - problem3d.v_lo
        self.nx, self.nv = self.g.shape[1], self.g.shape[2]

    def index(self, t):
        return int(np.argmin(np.abs(np.asarray(self.times) - t)))

    def g_at(self, it, x, v):
        ux = ((x - self.xlo) % self.L) / (self.L / self.nx)
        uv = ((v - self.vlo) % self.Lv) / (self.Lv / self.nv)
        i0, j0 = torch.floor(ux).long(), torch.floor(uv).long()
        wx, wv = ux - i0, uv - j0
        i0, i1 = i0 % self.nx, (i0 + 1) % self.nx
        j0, j1 = j0 % self.nv, (j0 + 1) % self.nv
        g = self.g[it]
        return ((1 - wx) * (1 - wv) * g[i0, j0] + wx * (1 - wv) * g[i1, j0]
                + (1 - wx) * wv * g[i0, j1] + wx * wv * g[i1, j1])

    def f(self, t, z):
        it = self.index(t)
        z = z.double()
        return (self.g_at(it, z[:, 0], z[:, 3]) * self.g_at(it, z[:, 1], z[:, 4])
                * self.g_at(it, z[:, 2], z[:, 5]))


@torch.no_grad()
def evaluate_run(run_dir: str | Path, truth_cache: Path, device=None) -> dict:
    """Error of a trained run against the product reference at 2^21 Sobol
    points and 41 times; writes eval/metrics.json and eval/series.csv."""
    run_dir = Path(run_dir)
    dev_ = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, problem, f_fn, cfg = load_checkpoint(run_dir, device=dev_)
    p0 = next(model.parameters())
    dev, dt_ = p0.device, p0.dtype
    times = eval_times(problem)
    truth = PendulumTruth(problem, dev, truth_cache)
    lo = torch.tensor(problem.domain_lo(), dtype=torch.float64)
    hi = torch.tensor(problem.domain_hi(), dtype=torch.float64)
    sob = torch.quasirandom.SobolEngine(6, scramble=True, seed=0)
    # the support is about 1e-3 of the box: 2^21 points for the norm estimate
    u = sob.draw(1 << 21, dtype=torch.float64)
    z = (lo + (hi - lo) * u).to(dev)
    rel = []
    for t in times:
        tt = torch.full((len(z),), t, device=dev, dtype=dt_)
        fm = torch.cat([f_fn(tt[i:i + (1 << 17)], z[i:i + (1 << 17)].to(dt_))
                        for i in range(0, len(z), 1 << 17)]).double()
        de = truth.f(t, z)
        rel.append(float((fm - de).norm() / de.norm().clamp_min(1e-300)))
    r = np.array(rel[1:])
    metrics = {"problem": problem.name, "family": "separable6d",
               "model": cfg.model, "residual": cfg.residual, "iters": cfg.iters,
               "n_params": sum(p.numel() for p in model.parameters()),
               "final_rel_l2": float(r[-1]), "mean_rel_l2": float(r.mean()),
               "max_rel_l2": float(r.max())}
    tj = run_dir / "train_time.json"
    if tj.exists():
        tr = json.loads(tj.read_text())
        metrics["train_seconds"] = tr.get("seconds")
        metrics["train_peak_bytes"] = tr.get("peak_cuda_bytes")
    out = run_dir / "eval"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    with open(out / "series.csv", "w") as fh:
        fh.write("t,rel_l2\n")
        for t, e in zip(times, rel):
            fh.write(f"{t},{e}\n")
    return metrics


def run_grid(ns, out_path: Path, truth_cache: Path, device="cuda",
             dtype=torch.float64) -> list:
    """Full-grid solver at each N of `ns`; error of its interpolant at the
    staggered points at T (and on the nodes, `grid_rel_l2`). Rows are merged
    into out_path (.json)."""
    from ..solvers.sl_3d3v import (OFFGRID_FRAC, flat_points, flat_points_axes,
                                   solve_3d3v, stagger_inplace)
    problem = make_problem("pendulum_3d")
    truth = PendulumTruth(problem, device, truth_cache)
    times = eval_times(problem)
    out_path = Path(out_path)
    rows = []
    for n in ns:
        gc.collect()
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()

        def observer(t, f, ctx):
            rec = {"t": t}
            if not ctx["final"]:
                return rec
            x, v, n_ = ctx["x"], ctx["v"], ctx["n"]
            f2 = f.view(n_ * n_, -1)
            wf = ctx["w_flat"]
            num = den = 0.0
            for a in range(0, n_ * n_, wf):
                b = min(a + wf, n_ * n_)
                zz = flat_points(x, v, a, b)
                d_ex = truth.f(t, zz)
                num += float((f2[a:b].reshape(-1).double() - d_ex).pow(2).sum())
                den += float(d_ex.pow(2).sum())
            rec["grid_rel_l2"] = math.sqrt(num / max(den, 1e-300))
            stagger_inplace(f, ctx)
            dx, dv = ctx["L"] / n_, ctx["Lv"] / ctx["nv"]
            g6 = [x + OFFGRID_FRAC[j] * dx for j in range(3)] \
                + [v + OFFGRID_FRAC[3 + j] * dv for j in range(3)]
            num = den = 0.0
            for a in range(0, n_ * n_, wf):
                b = min(a + wf, n_ * n_)
                zz = flat_points_axes(g6, a, b)
                d_ex = truth.f(t, zz)
                num += float((f2[a:b].reshape(-1).double() - d_ex).pow(2).sum())
                den += float(d_ex.pow(2).sum())
            rec["stag_rel_l2"] = math.sqrt(num / max(den, 1e-300))
            return rec

        try:
            res = solve_3d3v(problem, n, dt=DT, save_times=times, device=device,
                             dtype=dtype, observer=observer)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"n": n, "status": "oom"})
            continue
        row = {"n": n, "status": "ok", "seconds": res.seconds,
               "device": torch.device(device).type,
               "cpu_workers": int(os.environ.get("SLPINN_CPU_WORKERS", "1")),
               "peak_bytes": res.peak_bytes, "f_bytes": res.f_bytes,
               "steps": res.steps, "dt": res.dt, "records": [res.records[-1]]}
        rows.append(row)
        print(f"n = {n}: {res.seconds:.1f} s, peak {res.peak_bytes / 2 ** 30:.2f} GiB, "
              f"error at T {res.records[-1]['stag_rel_l2']:.4f}", flush=True)
        del res
        old = {r["n"]: r for r in (json.loads(out_path.read_text())
                                    if out_path.exists() else [])}
        for r in rows:
            old[r["n"]] = r
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps([old[k] for k in sorted(old)], indent=1))
    return rows
