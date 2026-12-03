"""Time-windowed flow map.

The horizon [0, T] is split into K windows [t_{k-1}, t_k]. Each window owns a
flow map Psi_k(tau, z) (identity at tau = 0), and the inverse characteristic
map is the composition

    Psi(t, z) = Psi_1(tau_1(t), Psi_2(tau_2(t), ... Psi_K(tau_K(t), z))),
    tau_k(t) = clamp(t - t_{k-1}, 0, t_k - t_{k-1}).

For t in window k the later maps see tau = 0 (identity) and the earlier ones
their full window length, so this *is* the semi-Lagrangian composition of
per-window backward maps, written as one batched expression. Properties:

- causal: Psi at time t depends only on the parameters of windows <= k(t);
  fitting late times cannot disturb early times, and every window's map is
  a short-time, near-identity map (the easy regime for a network);
- det grad Psi = prod_k det grad Psi_k = 1 when the sub-maps are symplectic;
- the residual of the composite along (1, u) is grad(Psi_<k) . R_k, so the
  composite vector residual vanishes iff every window's residual does.
"""

from __future__ import annotations

import torch
from torch import nn

from .base import FlowMap


class WindowedFlow(FlowMap):
    def __init__(self, flows: list[FlowMap], t_final: float, edges=None):
        super().__init__(flows[0].dim)
        self.flows = nn.ModuleList(flows)
        k = len(flows)
        if edges is None:
            e = torch.linspace(0.0, t_final, k + 1)
        else:
            e = torch.tensor([float(q) for q in edges])
            if len(e) != k + 1 or abs(float(e[0])) > 1e-12 \
                    or abs(float(e[-1]) - t_final) > 1e-9 or bool((e[1:] <= e[:-1]).any()):
                raise ValueError(f"window edges must be increasing from 0 to "
                                 f"{t_final} with {k + 1} entries, got {edges}")
        self.register_buffer("edges", e, persistent=False)

    def _taus(self, t: torch.Tensor):
        e = self.edges.to(t.dtype)
        return [torch.clamp(t - e[k], min=0.0) .clamp(max=float(e[k + 1] - e[k]))
                for k in range(len(self.flows))]

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        taus = self._taus(t)
        for k in reversed(range(len(self.flows))):
            z = self.flows[k](taus[k], z)
        return z

    def inverse(self, t: torch.Tensor, z0: torch.Tensor, **kw) -> torch.Tensor:
        taus = self._taus(t)
        z = z0
        for k in range(len(self.flows)):
            z = self.flows[k].inverse(taus[k], z, **kw)
        return z

    def position_at(self, s: torch.Tensor, t: torch.Tensor,
                    z: torch.Tensor) -> torch.Tensor:
        """X(s; t, z): phase-space position at time s <= t of the
        characteristic through (t, z), exactly from the window maps:
            X = prod_{k descending} Psi_k(tau_k(s))^{-1} o Psi_k(tau_k(t)).
        Windows entirely before s or after t contribute the identity, so the
        whole expression is batched with per-point (s, t). Exact when the
        sub-maps have analytic inverses (symplectic)."""
        ts, tt = self._taus(s), self._taus(t)
        for k in reversed(range(len(self.flows))):
            z = self.flows[k].inverse(ts[k], self.flows[k](tt[k], z))
        return z

    def window_index(self, t: torch.Tensor) -> torch.Tensor:
        """Window k(t) of each time (last window includes t = T)."""
        inner = self.edges[1:-1].to(t.dtype)
        return torch.bucketize(t, inner, right=True)

    def local_residual(self, t: torch.Tensor, z: torch.Tensor,
                       velocity: torch.Tensor) -> torch.Tensor:
        """Window-local vector residual: for a point in window k,
        d_t Psi_k(t - t_{k-1}, z) + u . grad Psi_k, the k-th map alone.

        The exact inverse map factors as Psi(t) = Psi(t_{k-1}) o Phi_k(t),
        where Phi_k (back to t_{k-1}) solves the same transport equation, so
        this residual characterises every window independently, and the
        parameters of a window see only its own time interval. Returns [N, d].
        """
        k_idx = self.window_index(t)
        out = torch.zeros_like(z)
        e = self.edges.to(t.dtype)
        for k, flow in enumerate(self.flows):
            m = k_idx == k
            if not bool(m.any()):
                continue
            t0 = float(e[k])
            _, tan = torch.func.jvp(lambda tt, zz: flow(tt - t0, zz),
                                    (t[m], z[m]),
                                    (torch.ones_like(t[m]), velocity[m]))
            out = out.index_put((m.nonzero(as_tuple=True)[0],), tan)
        return out

    def logdet(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        taus = self._taus(t)
        total = torch.zeros_like(t)
        for k in reversed(range(len(self.flows))):
            total = total + self.flows[k].logdet(taus[k], z)
            z = self.flows[k](taus[k], z)
        return total
