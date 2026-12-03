"""BGK shock tube: the fluid limit and the checks of the reference.

At nu = 100 the mean free path is about 0.01, and the solution at T is close
to that of the Euler equations with gamma = 3 (one velocity dimension). The
Riemann problem of each interface is solved exactly, and the waves are read
on the reference solution for comparison.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..problems import make_problem
from ..solvers.bgk_1d1v import moments_of, solve_bgk_1d1v


def euler_riemann(left, right, gamma: float = 3.0, t: float = 0.5) -> dict:
    """Exact Riemann solution of the Euler equations for states
    (rho, u, p): star pressure and velocity, wave speeds, positions at t
    (relative to the interface) and the state behind the right shock.
    Assumes a left rarefaction and a right shock (Sod configuration)."""
    rl, ul, pl = left
    rr, ur, pr = right
    cl, cr = math.sqrt(gamma * pl / rl), math.sqrt(gamma * pr / rr)
    g1, g2 = (gamma - 1) / (2 * gamma), (gamma + 1) / (2 * gamma)

    def fk(p, rk, pk, ck):
        if p > pk:                                   # shock
            a, b = 2 / ((gamma + 1) * rk), (gamma - 1) / (gamma + 1) * pk
            q = math.sqrt(a / (p + b))
            return (p - pk) * q, q * (1 - 0.5 * (p - pk) / (p + b))
        return (2 * ck / (gamma - 1) * ((p / pk) ** g1 - 1),     # rarefaction
                (p / pk) ** (-g2) / (rk * ck))

    p = 0.5 * (pl + pr)
    for _ in range(100):
        f1, d1 = fk(p, rl, pl, cl)
        f2, d2 = fk(p, rr, pr, cr)
        dp = (f1 + f2 + ur - ul) / (d1 + d2)
        p = max(1e-12, p - dp)
        if abs(dp) < 1e-14 * p:
            break
    u = 0.5 * (ul + ur) + 0.5 * (fk(p, rr, pr, cr)[0] - fk(p, rl, pl, cl)[0])
    s_shock = ur + cr * math.sqrt(g2 * p / pr + g1)
    rho_shock = rr * (p / pr + (gamma - 1) / (gamma + 1)) \
        / ((gamma - 1) / (gamma + 1) * p / pr + 1)
    c_star = cl * (p / pl) ** g1
    head, tail = ul - cl, u - c_star
    return {"p_star": p, "u_star": u, "shock_speed": s_shock,
            "mach": (s_shock - ur) / cr, "pressure_ratio": p / pr,
            "contact_speed": u, "fan": (head, tail),
            "at_t": {"fan": (head * t, tail * t), "contact": u * t,
                     "shock": s_shock * t},
            "behind_shock": {"rho": rho_shock, "u": u, "T": p / rho_shock, "p": p}}


def shock_state(x, m, interface: float = 0.5 * math.pi) -> dict:
    """Waves of the interface at `interface` read on the moments m = (rho, u,
    T) [3, Nx] at T, on the grid points (no interpolation). The state behind
    the shock is taken at the maximum of the temperature in the light gas;
    the shock is the first point where the velocity is below half of its
    value behind the shock, and its width is the distance between the first
    points below 90% and below 10% of that value. Positions are relative to
    the interface."""
    x = np.asarray(x)
    rho, u, T = (np.asarray(q, dtype=float) for q in m)
    right = np.nonzero(x > interface)[0]
    i_b = int(right[np.argmax(T[right])])
    u_b = u[i_b]

    def first_below(level):
        return next(x[i] for i in range(i_b, len(x)) if u[i] < level)

    state = {"rho": float(rho[i_b]), "u": float(u_b), "T": float(T[i_b]),
             "p": float(rho[i_b] * T[i_b])}
    return {"shock": float(first_below(0.5 * u_b) - interface),
            "width_90_10": float(first_below(0.1 * u_b) - first_below(0.9 * u_b)),
            "behind_shock": state}


def reference_convergence(nu: float = 100.0, device="cpu") -> dict:
    """Largest difference of (rho, u, T) at T between the reference
    (2048 x 512, dt 2.5e-4) and the solution with half the resolution and
    twice the time step, on the coarse x-grid."""
    problem = make_problem("bgk_shock", nu=nu)
    out = {}
    for name, (nx, nv, dt) in {"fine": (2048, 512, 2.5e-4),
                               "coarse": (1024, 256, 5e-4)}.items():
        sol = solve_bgk_1d1v(problem, nx=nx, nv=nv, dt=dt,
                             save_times=[problem.t_final], device=device)
        v = sol.v_grid
        m = moments_of(sol.f[-1], v, float(v[1] - v[0])).cpu()
        out[name] = m[:, ::2] if name == "fine" else m
    d = (out["fine"] - out["coarse"]).abs().amax(-1)
    return {"rho": float(d[0]), "u": float(d[1]), "T": float(d[2])}


@torch.no_grad()
def map_against_free_streaming(model, problem, times, v_max: float = 4.0,
                               n: int = 256) -> list[dict]:
    """Largest difference between the learned map and the free-streaming map
    (x - v t, v) on |v| <= v_max, at the given times."""
    p0 = next(model.parameters())
    x = torch.linspace(problem.x_lo, problem.x_hi, n, device=p0.device, dtype=p0.dtype)
    v = torch.linspace(-v_max, v_max, n, device=p0.device, dtype=p0.dtype)
    z = torch.cartesian_prod(x, v)
    out = []
    for t in times:
        tt = torch.full((len(z),), float(t), device=z.device, dtype=z.dtype)
        psi = model(tt, z)
        out.append({"t": float(t),
                    "x": float((psi[:, 0] - (z[:, 0] - z[:, 1] * tt)).abs().max()),
                    "v": float((psi[:, 1] - z[:, 1]).abs().max())})
    return out
