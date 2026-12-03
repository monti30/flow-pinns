"""Evaluation of a trained run in one and two dimensions against a reference
solution on a grid.

Writes <run_dir>/eval/:
  metrics.json   errors at T and averaged over time, invariants, rates
  series.csv     errors and diagnostics against time, model and reference
  fields.npz     model and reference fields at the plot times

The reference is computed once per problem and cached in `ref_dir`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..physics.density import eval_on_mesh
from ..physics.poisson import electric_field, electric_field_2d
from ..training.trainer import load_checkpoint

# reference solvers: fine grid, stride down to the evaluation grid, time step
#   1d:    (nx, dt)                       pseudo-spectral, solvers/transport1d.py
#   phase: (nx, nv, stride, dt)           spectral SL, solvers/semi_lagrangian.py
#   gc:    (nx, ny, stride, dt)           pseudo-spectral, solvers/guiding_center.py
#   bgk:   (nx, nv, x-stride, dt)         Strang splitting, solvers/bgk_1d1v.py
REFERENCE = {
    "varadv": (1024, 1e-3),
    "advreact": (1024, 1e-3),
    "pendulum": (1024, 1024, 4, 1 / 128),
    "landau_k05": (512, 512, 2, 1 / 64),
    "two_stream": (1024, 2048, 4, 1 / 128),
    "guiding_center": (1024, 512, 4, 0.0025),
    "bgk_shock": (2048, 512, 8, 1 / 4000),
}


def family(problem) -> str:
    if problem.dim == 1:
        return "1d"
    if problem.has_field and problem.field_kind == "guiding_center":
        return "gc"
    if problem.moment_source:
        return "bgk"
    if problem.dim == 2:
        return "phase"
    raise ValueError(f"no grid evaluator for {problem.name} (dim {problem.dim})")


def eval_times(problem, nt: int = 41) -> list[float]:
    """Uniform times in [0, T] (61 for Vlasov-Poisson) plus the plot times."""
    if family(problem) == "phase" and problem.has_field:
        nt = max(nt, 61)
    return sorted(set(np.linspace(0.0, problem.t_final, nt).round(9).tolist()
                      + [float(t) for t in problem.plot_times]))


def _key(problem, problem_kwargs, times, setting) -> str:
    payload = {"name": problem.name, "kw": problem_kwargs, "T": problem.t_final,
               "times": [round(float(t), 9) for t in times],
               "setting": list(setting)}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def reference(problem, problem_kwargs, times, device, ref_dir: Path):
    """dict(grids=[...], f=[Nt, *shape] (cpu float64), times, solve_seconds),
    cached in ref_dir/<problem>/reference_<key>.pt."""
    fam = family(problem)
    setting = REFERENCE[problem.name]
    cache = Path(ref_dir) / problem.name / \
        f"reference_{_key(problem, problem_kwargs, times, setting)}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    t0 = time.time()
    dev = device if torch.device(device).type == "cuda" else "cpu"
    tl = [float(t) for t in times]
    if fam == "1d":
        from ..solvers.transport1d import solve_transport_1d
        sol = solve_transport_1d(problem, nx=setting[0], dt=setting[1],
                                 save_times=tl, device=dev)
        out = {"grids": [sol.x_grid.cpu()], "f": sol.f.cpu()}
    elif fam == "gc":
        from ..solvers.guiding_center import solve_guiding_center
        nx, ny, s, dt = setting
        sol = solve_guiding_center(problem, nx=nx, ny=ny, dt=dt,
                                   save_times=tl, device=dev)
        out = {"grids": [sol.x_grid[::s].cpu(), sol.y_grid[::s].cpu()],
               "f": sol.omega[:, ::s, ::s].cpu()}
    elif fam == "bgk":
        from ..solvers.bgk_1d1v import solve_bgk_1d1v
        nx, nv, s, dt = setting
        ref = solve_bgk_1d1v(problem, nx=nx, nv=nv, dt=dt, save_times=tl,
                             device=dev)
        # x is subsampled; the velocity grid is kept (the moments of both
        # solutions are computed on it)
        out = {"grids": [ref.x_grid[::s].cpu(), ref.v_grid.cpu()],
               "f": ref.f[:, ::s, :].cpu()}
    else:
        from ..solvers.semi_lagrangian import solve_reference
        nx, nv, s, dt = setting
        ref = solve_reference(problem, nx=nx, nv=nv, dt=dt, save_times=tl,
                              device=dev)
        out = {"grids": [ref.x_grid[::s].cpu(), ref.v_grid[::s].cpu()],
               "f": ref.f[:, ::s, ::s].cpu()}
    out["solve_seconds"] = time.time() - t0
    out["times"] = tl
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache)
    return out


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------

def cell_area(problem, grids) -> float:
    lo, hi = problem.domain_lo(), problem.domain_hi()
    a = 1.0
    for j, g in enumerate(grids):
        a *= (hi[j] - lo[j]) / len(g)
    return a


def field_rms(problem, f, grids):
    """Root-mean-square electric field E_rms(t) from f[Nt, Nx, Nv]."""
    dv = (problem.v_hi - problem.v_lo) / len(grids[1])
    rho = f.sum(-1) * dv
    e = electric_field(rho, problem.length)
    return e.pow(2).mean(-1).sqrt()


def gc_invariants(problem, w, grids):
    """Energy 1/2 int |u|^2, enstrophy int w^2 and max |w| of the vorticity."""
    lo, hi = problem.domain_lo(), problem.domain_hi()
    lengths = (hi[0] - lo[0], hi[1] - lo[1])
    e = electric_field_2d(w, lengths)            # E = -grad psi
    dA = cell_area(problem, grids)
    energy = 0.5 * e.pow(2).sum((1, 2, 3)) * dA
    enst = w.pow(2).sum((1, 2)) * dA
    return energy, enst, w.abs().amax((1, 2))


def fit_rate(times, y, lo_frac=0.02, hi_frac=0.3):
    """Exponential growth rate of y(t) over its linear phase: the window where
    the reference rises from lo_frac to hi_frac of its maximum (log-fit)."""
    t = np.asarray(times)
    y = np.asarray(y)
    ymax = y.max()
    i_peak = int(np.argmax(y))
    idx = [i for i in range(1, i_peak + 1)
           if lo_frac * ymax <= y[i] <= hi_frac * ymax]
    if len(idx) < 3:
        return None, None
    A = np.vstack([t[idx], np.ones(len(idx))]).T
    sol = np.linalg.lstsq(A, np.log(y[idx]), rcond=None)[0]
    return float(sol[0]), (float(t[idx[0]]), float(t[idx[-1]]))


def fit_on_window(times, y, win):
    t = np.asarray(times)
    i0 = int(np.argmin(np.abs(t - win[0])))
    i1 = int(np.argmin(np.abs(t - win[1])))
    ly = np.log(np.asarray(y)[i0:i1 + 1])
    A = np.vstack([t[i0:i1 + 1], np.ones(len(ly))]).T
    return float(np.linalg.lstsq(A, ly, rcond=None)[0][0])


def fit_damping(times, y):
    """Damping rate: least-squares line through the log of the local maxima."""
    t = np.asarray(times)
    y = np.clip(np.asarray(y), 1e-14, None)
    pk = [i for i in range(1, len(t) - 1) if y[i] >= y[i - 1] and y[i] >= y[i + 1]]
    pk = [i for i in pk if y[i] > 1e-9]
    if len(pk) < 2:
        return None
    A = np.vstack([t[pk], np.ones(len(pk))]).T
    return float(np.linalg.lstsq(A, np.log(y[pk]), rcond=None)[0][0])


def _plot_idx(times, plot_times, k=10):
    t = np.asarray(times)
    idx = sorted({int(np.argmin(np.abs(t - pt))) for pt in plot_times})
    return idx[-k:] if len(idx) > k else idx


# ---------------------------------------------------------------------------

def evaluate_run(run_dir: str | Path, ref_dir: str | Path, device=None,
                 nt: int = 41) -> dict:
    """Evaluate the checkpoint in run_dir; returns the metrics."""
    run_dir = Path(run_dir)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, problem, f_fn, cfg = load_checkpoint(run_dir, device=dev)
    # a closed-form map (exact-map control) has no parameter: use a buffer
    _ref = next(model.parameters(), None)
    if _ref is None:
        _ref = next(model.buffers())
    device, dtype = _ref.device, _ref.dtype
    fam = family(problem)
    times = eval_times(problem, nt)
    times_t = torch.tensor(times, dtype=torch.float64)

    ref = reference(problem, cfg.problem_kwargs, times, str(device), ref_dir)
    grids = [g.to(device=device, dtype=dtype) for g in ref["grids"]]
    t0 = time.time()
    with torch.no_grad():
        f_m = eval_on_mesh(f_fn, times_t.to(device=device, dtype=dtype), grids,
                           chunk_size=1 << 17).double().cpu()
    infer_s = time.time() - t0
    f_r = ref["f"].double()
    grids_c = [g.double().cpu() for g in ref["grids"]]

    nt_ = len(times)
    diff = (f_m - f_r).reshape(nt_, -1)
    rnorm = f_r.reshape(nt_, -1).pow(2).sum(-1).sqrt().clamp_min(1e-30)
    rel_l2 = diff.pow(2).sum(-1).sqrt() / rnorm
    linf = diff.abs().amax(-1)
    dA = cell_area(problem, grids_c)
    series = {"rel_l2": rel_l2, "linf": linf,
              "mass": f_m.reshape(nt_, -1).sum(-1) * dA,
              "mass_ref": f_r.reshape(nt_, -1).sum(-1) * dA,
              "min": f_m.reshape(nt_, -1).amin(-1),
              "min_ref": f_r.reshape(nt_, -1).amin(-1),
              "max": f_m.reshape(nt_, -1).amax(-1),
              "max_ref": f_r.reshape(nt_, -1).amax(-1)}
    metrics = {"problem": problem.name, "family": fam,
               "model": cfg.model, "residual": cfg.residual, "iters": cfg.iters,
               "final_rel_l2": float(rel_l2[-1]), "max_rel_l2": float(rel_l2.max()),
               "mean_rel_l2": float(rel_l2.mean()),
               "final_linf": float(linf[-1]),
               "mass_drift_rel": float(((series["mass"] - series["mass"][0]).abs().max()
                                        / series["mass"][0].abs().clamp_min(1e-30))),
               "mass_err_rel": float(((series["mass"] - series["mass_ref"]).abs().max()
                                      / series["mass_ref"].abs().max().clamp_min(1e-30))),
               "min_model": float(series["min"].min()),
               "min_ref": float(series["min_ref"].min()),
               "max_model": float(series["max"].max()),
               "max_ref": float(series["max_ref"].max()),
               "ref_solve_seconds": ref.get("solve_seconds"),
               "inference_seconds": infer_s,
               "n_params": sum(p.numel() for p in model.parameters()),
               "rel_l2_at_plot_times": {f"{times[i]:g}": float(rel_l2[i]) for i in
                                        _plot_idx(times, problem.plot_times or
                                                  [problem.t_final])}}
    tt = run_dir / "train_time.json"
    if tt.exists():
        metrics["train_seconds"] = json.loads(tt.read_text())["seconds"]

    if fam == "phase" and problem.has_field:
        series["e_rms"] = field_rms(problem, f_m, grids_c)
        series["e_rms_ref"] = field_rms(problem, f_r, grids_c)
        if problem.name.startswith("landau"):
            metrics["damping_model"] = fit_damping(times, series["e_rms"])
            metrics["damping_ref"] = fit_damping(times, series["e_rms_ref"])
        else:
            g_r, win = fit_rate(times, series["e_rms_ref"].numpy())
            metrics["growth_ref"], metrics["growth_window"] = g_r, win
            if win is not None:
                metrics["growth_model"] = fit_on_window(times,
                                                        series["e_rms"].numpy(), win)
        metrics["e_rms_rel_err_max"] = float(
            ((series["e_rms"] - series["e_rms_ref"]).abs()
             / series["e_rms_ref"].abs().max()).max())
    if fam == "gc":
        en, es, mx = gc_invariants(problem, f_m, grids_c)
        en_r, es_r, mx_r = gc_invariants(problem, f_r, grids_c)
        series.update({"energy": en, "energy_ref": en_r, "enstrophy": es,
                       "enstrophy_ref": es_r, "max_abs": mx, "max_abs_ref": mx_r})
        metrics["energy_drift_rel"] = float((en - en[0]).abs().max() / en[0])
        metrics["enstrophy_drift_rel"] = float((es - es[0]).abs().max() / es[0])
        metrics["max_abs_drift"] = float((mx - mx[0]).abs().max())
        # amplitude of the seeded mode |omega_hat(kx index 1)|
        amp = torch.fft.fft2(f_m).abs()[:, 1, :].pow(2).sum(-1).sqrt()
        amp_r = torch.fft.fft2(f_r).abs()[:, 1, :].pow(2).sum(-1).sqrt()
        series["mode"], series["mode_ref"] = amp, amp_r
        g_r, win = fit_rate(times, amp_r.numpy(), lo_frac=0.0, hi_frac=0.5)
        metrics["growth_ref"], metrics["growth_window"] = g_r, win
        if win is not None:
            metrics["growth_model"] = fit_on_window(times, amp.numpy(), win)
    if fam == "bgk":
        # density, mean velocity and temperature of both solutions on the
        # evaluation grid (uniform in v, weight dv), their errors and the
        # three conserved quantities
        from ..solvers.bgk_1d1v import moments_of
        v = grids_c[1]
        dv = float(v[1] - v[0])
        dx = float(grids_c[0][1] - grids_c[0][0])
        m_m, m_r = moments_of(f_m, v, dv), moments_of(f_r, v, dv)   # [Nt, 3, Nx]
        scale = {"rho": m_r[:, 0].pow(2).mean(-1).sqrt(),
                 "u": m_r[:, 2].mean(-1).sqrt(),                   # thermal speed
                 "T": m_r[:, 2].pow(2).mean(-1).sqrt()}
        for j, k in enumerate(("rho", "u", "T")):
            series[f"err_{k}"] = (m_m[:, j] - m_r[:, j]).pow(2).mean(-1).sqrt() \
                / scale[k]
            metrics[f"final_err_{k}"] = float(series[f"err_{k}"][-1])
            metrics[f"mean_err_{k}"] = float(series[f"err_{k}"].mean())
        for name, w in (("mass", torch.ones_like(v)), ("momentum", v),
                        ("energy", 0.5 * v ** 2)):
            q_m = (f_m * w).sum((1, 2)) * dv * dx
            q_r = (f_r * w).sum((1, 2)) * dv * dx
            series[f"{name}_q"], series[f"{name}_q_ref"] = q_m, q_r
        e0 = series["energy_q"][0].abs()
        metrics["energy_drift_rel"] = float(
            (series["energy_q"] - series["energy_q"][0]).abs().max() / e0)
        # momentum is zero by symmetry: drift relative to the mass
        metrics["momentum_drift"] = float(series["momentum_q"].abs().max()
                                          / series["mass_q"][0])

    out = run_dir / "eval"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    with open(out / "series.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        keys = list(series)
        w.writerow(["t"] + keys)
        for i, t in enumerate(times):
            w.writerow([t] + [float(series[k][i]) for k in keys])
    idx = _plot_idx(times, problem.plot_times or [problem.t_final])
    np.savez_compressed(out / "fields.npz", times=np.asarray(times)[idx],
                        model=f_m[idx].numpy().astype(np.float32),
                        ref=f_r[idx].numpy().astype(np.float32),
                        **{f"grid{j}": g.numpy() for j, g in enumerate(grids_c)})
    return metrics


@torch.no_grad()
def xt_plane(run_dir, cache: Path, nt: int = 161, nx: int = 1024,
             device="cpu", refresh: bool = False) -> dict:
    """One-dimensional cases: reference (N = 1024, dt = 1e-3) and model on
    the (x, t) plane, nt times. Cached in `cache` (.npz); `refresh`
    recomputes it."""
    from ..solvers.transport1d import solve_transport_1d
    cache = Path(cache)
    if cache.exists() and not refresh:
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    model, problem, f_fn, _ = load_checkpoint(run_dir, device=device)
    dtype = next(model.parameters()).dtype
    times = np.linspace(0.0, problem.t_final, nt)
    sol = solve_transport_1d(problem, nx=nx, dt=1e-3,
                             save_times=[float(t) for t in times], device="cpu")
    # with the quadrature every point costs n_nodes inverse-map solves
    chunk = 1 << 14 if getattr(model, "rate", None) is not None else 1 << 17
    f_m = eval_on_mesh(f_fn, torch.tensor(times, dtype=dtype, device=device),
                       [sol.x_grid.to(device=device, dtype=dtype)],
                       chunk_size=chunk)
    out = {"t": times, "x": sol.x_grid.double().numpy(),
           "ref": sol.f.double().numpy(), "model": f_m.double().cpu().numpy()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out
