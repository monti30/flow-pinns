"""Duhamel quadrature along the learned characteristics.

For  d_t f + u . grad f = -nu f + g(t, z)  (constant rate; BGK: g = nu M[f]),

    f(t, z) = f0(Psi(t, z)) e^{-nu t} + int_0^t e^{-nu (t - s)} g(s, X(s; t, z)) ds,

with X(s; t, z) the position at time s of the characteristic through (t, z).
With `exp_nodes` the integral is written in the variable u = e^{-nu (t - s)},

    int_0^t e^{-nu (t - s)} g ds = (1 / nu) int_{e^{-nu t}}^1 g(s(u)) du,

and Gauss–Legendre is applied in u: the nodes follow the exponential weight,
so the rule stays accurate when nu t is large (collisional regime).
X = Psi(s)^{-1} o Psi(t) is exact for the shear map; for the unconstrained map
the inverse is computed by Newton iterations. For BGK, g = nu M[rho, u, T](s, x)
with the moments taken from a (t, x) table that the trainer refreshes by
Picard iteration; the table is a registered buffer, so a checkpoint is
self-contained. Only the map is trained (its vector residual); the source
integral is computed.

Variable rate (`rate` given):  d_t f + u . grad f = S(t, z) f + g(t, z)  with

    f(t, z) = f0(Psi(t, z)) e^{int_0^t S} + int_0^t e^{int_s^t S} g(s, X(s)) ds,

S and g evaluated on the characteristic X(.; t, z). The same Gauss–Legendre
nodes s_j carry both integrals: int_{s_j}^t S is the integral of the polynomial
that interpolates S at the nodes (matrix `tail`, exact for that polynomial).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..physics.moments import maxwellian
from ..physics.poisson import interp_periodic
from .base import FlowMap


class ExactFlow(FlowMap):
    """Closed-form inverse characteristic map of a problem (no parameters);
    the control that separates the error of the map from that of the
    quadrature and of the moment table."""

    def __init__(self, problem):
        super().__init__(problem.dim)
        if problem.map_exact is None or problem.map_inverse_exact is None:
            raise ValueError(f"{problem.name} has no exact map / inverse")
        self._map = problem.map_exact
        self._inv = problem.map_inverse_exact

    def forward(self, t, z):
        return self._map(t, z)

    def inverse(self, t, z0, **_):
        return self._inv(t, z0)

    def logdet(self, t, z):
        return torch.zeros_like(t)


class DuhamelQuadrature(FlowMap):
    def __init__(self, flow: FlowMap, f0, nu: float, problem, n_times: int,
                 n_x: int, n_nodes: int = 8, exp_nodes: bool = False,
                 rate=None):
        super().__init__(flow.dim)
        self.flow = flow
        self.f0 = f0
        self.nu = float(nu)
        self.n_nodes = n_nodes
        self.exp_nodes = exp_nodes
        # variable rate S(t, z): callable; None = constant rate -nu
        self.rate = rate
        if rate is not None and (exp_nodes or problem.moment_source):
            raise ValueError("variable-rate quadrature: no exp_nodes, no "
                             "moment source")
        self.x_lo, self.length = problem.x_lo, problem.length
        # known forcing g(t, z): no moment table needed
        self.known_forcing = None if problem.moment_source else problem.forcing
        xi, w = np.polynomial.legendre.leggauss(n_nodes)
        self.register_buffer("xi", torch.tensor(xi, dtype=torch.float32))
        self.register_buffer("wq", torch.tensor(w, dtype=torch.float32))
        if rate is not None:
            # tail[j, k] = int_{xi_j}^1 L_k, L_k the Lagrange basis of the nodes
            leg = np.polynomial.legendre
            coef = np.linalg.solve(leg.legvander(xi, n_nodes - 1),
                                   np.eye(n_nodes))          # column k: L_k
            prim = leg.legint(coef, axis=0)
            tail = (leg.legval(1.0, prim)[None, :]
                    - leg.legval(xi, prim).T)                # [j, k]
            self.register_buffer("tail", torch.tensor(tail, dtype=torch.float32))
        if problem.moment_source:
            # (rho, u, T) table: [n_times, 3, n_x]
            self.register_buffer("table", torch.zeros(n_times, 3, n_x))
            self.register_buffer("table_times",
                                 torch.linspace(0.0, problem.t_final, n_times))

    # FlowMap interface -> the map
    def forward(self, t, z):
        return self.flow(t, z)

    def inverse(self, t, z0, **kw):
        return self.flow.inverse(t, z0, **kw)

    def logdet(self, t, z):
        return self.flow.logdet(t, z)

    def spatial_jacobian(self, t, z):
        return self.flow.spatial_jacobian(t, z)

    @torch.no_grad()
    def set_table(self, values: torch.Tensor) -> None:
        self.table.copy_(values.to(self.table))

    @torch.no_grad()
    def sweep(self, moment_fn, relax: float = 1.0, inner_iters: int = 3) -> None:
        """One Gauss–Seidel sweep of the Picard iteration, forward in time:
        entry j is recomputed from f(t_j), whose Duhamel integral only uses
        table entries at s < t_j (already updated in this sweep). The Volterra
        structure makes a few sweeps converge, instead of ~(nu T) e plain
        Picard refreshes."""
        for j in range(len(self.table_times)):
            # entry j also enters its own Duhamel integral through the last
            # table interval (interpolation between j-1 and j): a few inner
            # fixed-point iterations (contraction ~ nu dt / 2) resolve it
            for inner in range(1 if j == 0 else inner_iters):
                new = moment_fn(self.table_times[j:j + 1])[0]
                if j == 0 or relax >= 1.0:
                    self.table[j].copy_(new.to(self.table))
                else:
                    self.table[j].mul_(1 - relax).add_(new.to(self.table),
                                                       alpha=relax)

    def _position(self, s, t, z):
        if hasattr(self.flow, "position_at"):
            return self.flow.position_at(s, t, z)
        z0 = self.flow(t, z)
        if type(self.flow).inverse is FlowMap.inverse:
            # no analytic inverse (unconstrained map): Newton, started on the
            # chord between the foot (s = 0) and the point (s = t)
            # (in blocks: the Jacobian of the Newton step is taken per sample)
            w = (s / t.clamp_min(1e-12)).clamp(0.0, 1.0).unsqueeze(-1)
            init = z0 + w * (z - z0)
            n = 1 << 14
            return torch.cat([self.flow.inverse(s[i:i + n], z0[i:i + n],
                                                init=init[i:i + n], damped=True)
                              for i in range(0, len(s), n)])
        return self.flow.inverse(s, z0)

    def _sample(self, s, x):
        """(rho, u, T) at times s [M] and positions x [M, 1]."""
        T = self.table_times.to(s.dtype)
        u = (s - T[0]) / (T[1] - T[0])
        i0 = torch.floor(u).long().clamp(0, len(T) - 2)
        w = (u - i0.to(u.dtype)).clamp(0.0, 1.0).unsqueeze(-1)
        vals = self.table.to(s.dtype)
        a = torch.stack([interp_periodic(vals[:, c], self.x_lo, self.length,
                                         x[:, 0], i0) for c in range(3)], -1)
        b = torch.stack([interp_periodic(vals[:, c], self.x_lo, self.length,
                                         x[:, 0], i0 + 1) for c in range(3)], -1)
        return (1 - w) * a + w * b

    def _variable(self, t, z):
        """(int_0^t S, C) on the characteristic through (t, z), variable rate."""
        n, q = len(t), self.n_nodes
        xi, wq = self.xi.to(t.dtype), self.wq.to(t.dtype)
        half = 0.5 * t.unsqueeze(-1)                                  # [n, 1]
        s = (half * (1.0 + xi)).reshape(-1)                           # [n q]
        X = self._position(s, t.repeat_interleave(q),
                           z.repeat_interleave(q, dim=0))
        S = self.rate(s, X).view(n, q)
        total = half.squeeze(-1) * (S * wq).sum(-1)
        if self.known_forcing is None:
            return total, torch.zeros_like(total)
        tail = half * (S @ self.tail.to(t.dtype).T)                   # int_{s_j}^t S
        g = self.known_forcing(s, X).view(n, q)
        return total, half.squeeze(-1) * (wq * torch.exp(tail) * g).sum(-1)

    def correction(self, t, z):
        if self.rate is not None:
            return self._variable(t, z)[1]
        n, q = len(t), self.n_nodes
        xi = self.xi.to(t.dtype)
        wq = self.wq.to(t.dtype)
        if self.exp_nodes:
            u_lo = torch.exp(-self.nu * t).unsqueeze(-1)              # [n, 1]
            uu = u_lo + 0.5 * (1.0 - u_lo) * (1.0 + xi)               # [n, q]
            s = (t.unsqueeze(-1) + torch.log(uu) / self.nu).clamp_min(0.0)
            s = s.reshape(-1)
        else:
            s = (0.5 * t.unsqueeze(-1) * (1.0 + xi)).reshape(-1)      # [n q]
        tt = t.repeat_interleave(q)
        zz = z.repeat_interleave(q, dim=0)
        X = self._position(s, tt, zz)
        if self.known_forcing is not None:
            g = self.known_forcing(s, X)
        else:
            prim = self._sample(s, X[:, :1])
            g = self.nu * maxwellian(prim[:, 0], prim[:, 1:2], prim[:, 2],
                                     X[:, 1:2])
        if self.exp_nodes:
            return 0.5 * (1.0 - u_lo.squeeze(-1)) / self.nu \
                * (g.view(n, q) * wq).sum(-1)
        g = g * torch.exp(-self.nu * (tt - s))
        return 0.5 * t * (g.view(n, q) * wq).sum(-1)

    def density(self, t, z):
        if self.rate is not None:
            total, corr = self._variable(t, z)
            return self.f0(self.flow(t, z)) * torch.exp(total) + corr
        return self.f0(self.flow(t, z)) * torch.exp(-self.nu * t) \
            + self.correction(t, z)
