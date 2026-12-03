"""Pendulum: invariants of the solution, and the trained map composed with
initial conditions that were not used in the training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..physics.density import eval_on_mesh
from ..physics.diagnostics import casimirs_from_f_grid
from ..training.trainer import load_checkpoint


def _cell(problem, n0, n1):
    lo, hi = problem.domain_lo(), problem.domain_hi()
    return (hi[0] - lo[0]) / n0 * (hi[1] - lo[1]) / n1


def _series(c):
    return {k: v.double().cpu().tolist() for k, v in c.items()}


@torch.no_grad()
def invariants(runs: dict, out: Path, n: int = 512, nt: int = 31,
               device=None) -> dict:
    """Mass, int f^2, entropy -int f ln f and the extrema against time, by the
    midpoint rule on a cell-centred n^2 grid, for each run of `runs`
    (label -> run dir). Written to `out` (.json)."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    result = None
    for label, rd in runs.items():
        model, problem, f_fn, _ = load_checkpoint(rd, device=dev)
        dtype = next(model.parameters()).dtype
        if result is None:
            lo, hi = problem.domain_lo(), problem.domain_hi()
            times = np.linspace(0.0, problem.t_final, nt).round(9).tolist()
            grids = [lo[j] + (hi[j] - lo[j]) / n
                     * (0.5 + torch.arange(n, device=dev, dtype=dtype))
                     for j in range(2)]
            tt = torch.tensor(times, device=dev, dtype=dtype)
            result = {"problem": problem.name, "times": times, "sampling_grid": n,
                      "series": {}}
        f = eval_on_mesh(f_fn, tt, grids)
        result["series"][label] = _series(
            casimirs_from_f_grid(f.double(), _cell(problem, n, n)))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1))
    return result


# Initial conditions that played no part in the training. (kind, centre, size):
# "blob" is the Gaussian of the training condition (sigma 0.3) at another
# centre, "aniso" a Gaussian with sizes (sigma_x, sigma_v).
UNSEEN = (
    ("blob", (0.0, -1.2), 0.3), ("blob", (1.2, 0.0), 0.3), ("blob", (-1.2, 0.0), 0.3),
    ("blob", (0.0, 0.6), 0.3), ("blob", (0.8, 0.8), 0.3), ("blob", (2.0, 0.0), 0.3),
    ("aniso", (0.5, -0.6), (0.6, 0.2)),
)


def unseen_condition(kind, centre, size):
    """(g0, inside): g0 acts on numpy feet [N, 2] (x periodic); `inside` tells
    whether the condition lies inside the separatrix H = v^2/2 - cos x = 1
    (two standard deviations)."""
    cx, cv = centre
    sx, sv = size if kind == "aniso" else (size, size)

    def g0(q):
        dx = np.mod(q[:, 0] - cx + np.pi, 2 * np.pi) - np.pi
        dv = q[:, 1] - cv
        return np.exp(-0.5 * ((dx / sx) ** 2 + (dv / sv) ** 2))

    th = np.linspace(0, 2 * np.pi, 181)
    bx, bv = cx + 2.0 * sx * np.cos(th), cv + 2.0 * sv * np.sin(th)
    return g0, bool((0.5 * bv ** 2 - np.cos(bx)).max() < 1.0)


@torch.no_grad()
def unseen_feet(run_dir, cache: Path, n: int = 256, n_times: int = 13,
                refresh: bool = False) -> dict:
    """Feet of the characteristics through a cell-centred n x n grid, from the
    trained map and from backward RK4 integration (float64), at n_times - 1
    times. Cached in `cache` (.npz); `refresh` recomputes it."""
    from ..solvers.characteristics import trace_back
    cache = Path(cache)
    if cache.exists() and not refresh:
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    model, problem, _, _ = load_checkpoint(run_dir, device="cpu")
    lo, hi = problem.domain_lo(), problem.domain_hi()
    g = [lo[j] + (hi[j] - lo[j]) / n * (0.5 + torch.arange(n, dtype=torch.float64))
         for j in range(2)]
    xx, vv = torch.meshgrid(*g, indexing="ij")
    z64 = torch.stack([xx.reshape(-1), vv.reshape(-1)], -1)
    times = np.linspace(0.0, problem.t_final, n_times)[1:]
    exact, learned = [], []
    for t in times:
        tt = torch.full((len(z64),), float(t), dtype=torch.float64)
        exact.append(trace_back(problem, tt, z64, max(200, int(80 * t)))[0].numpy())
        learned.append(model(tt.float(), z64.float()).double().numpy())
    out = {"t": times, "exact": np.array(exact), "learned": np.array(learned),
           "grid0": g[0].numpy(), "grid1": g[1].numpy()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def unseen_errors(d: dict) -> dict:
    """Relative L2 error against time of every unseen condition and of the
    training condition, and the relative change of the mass of SL-PINN
    (midpoint rule on the grid of the feet; with the exact feet as a check)."""
    t = d["t"]

    def errors(g0):
        return np.array([np.linalg.norm(g0(d["learned"][k]) - g0(d["exact"][k]))
                         / np.linalg.norm(g0(d["exact"][k])) for k in range(len(t))])

    training = unseen_condition("blob", (0.0, 1.2), 0.3)[0]
    conds = [unseen_condition(*c) for c in UNSEEN]
    q0 = np.stack(np.meshgrid(d["grid0"], d["grid1"], indexing="ij"), -1).reshape(-1, 2)

    def mass_drift(g0, feet):
        m0 = float(g0(q0).sum())
        return np.array([abs(float(g0(feet[k]).sum()) / m0 - 1.0)
                         for k in range(len(t))])

    return {"err": np.array([errors(g0) for g0, _ in conds]),
            "inside": np.array([ins for _, ins in conds]),
            "err_train": errors(training),
            "mass": np.array([mass_drift(g0, d["learned"]) for g0, _ in conds]),
            "mass_train": mass_drift(training, d["learned"]),
            "mass_exact": np.array([mass_drift(g0, d["exact"]) for g0, _ in conds]),
            "conditions": conds}
