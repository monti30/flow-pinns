"""Backward characteristic tracer (reference for prescribed-velocity problems).

For d_t f + u(t, z) . grad f = S(t, z) f with a *prescribed* u (no
self-consistent field), the exact solution is

    f(t, z) = f0(Z(0)) exp( int_0^t S(s, Z(s)) ds ),   dZ/ds = u(s, Z), Z(t) = z.

Each query point carries its own t, so the ODE is integrated in the
normalised time tau in [1, 0] (s = tau t): dZ/dtau = t u(tau t, Z), batched
classical RK4 in float64. With enough steps this is accurate to round-off
for smooth u, independent of how rough f0 is (f0 is only evaluated at the
foot of the characteristic). It is the pointwise reference in four and six
dimensions, where no grid reference is affordable.
"""

from __future__ import annotations

import torch


def trace_back(problem, t: torch.Tensor, z: torch.Tensor, n_steps: int = 400,
               with_rate: bool = True):
    """Return (Z0 [N, d], A [N]) for query points (t [N], z [N, d])."""
    vel = lambda s, q: problem.phase_velocity(s, q, None)  # noqa: E731
    rate = problem.rate if (with_rate and problem.rate is not None) else None
    h = -1.0 / n_steps
    q = z.clone()
    a = torch.zeros_like(t)
    tc = t.unsqueeze(-1)

    def F(tau, q_):
        s = tau * t
        dq = tc * vel(s, q_)
        da = t * rate(s, q_) if rate is not None else torch.zeros_like(t)
        return dq, da

    with torch.no_grad():
        for n in range(n_steps):
            tau = 1.0 + n * h
            k1q, k1a = F(tau, q)
            k2q, k2a = F(tau + h / 2, q + h / 2 * k1q)
            k3q, k3a = F(tau + h / 2, q + h / 2 * k2q)
            k4q, k4a = F(tau + h, q + h * k3q)
            q = q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
            a = a + h / 6 * (k1a + 2 * k2a + 2 * k3a + k4a)
    # dA/dtau integrated from 1 -> 0 gives A(0) - A(1) = -int; flip the sign.
    return q, -a


def trace_forward(problem, t: torch.Tensor, z0: torch.Tensor,
                  n_steps: int = 400) -> torch.Tensor:
    """Forward characteristics: Z(t) for dZ/ds = u(s, Z), Z(0) = z0 (per-point
    t [N]). The inverse of `trace_back`'s map; used to draw points on the
    support of f(t, .) by pushing samples of f0 forward."""
    vel = lambda s, q: problem.phase_velocity(s, q, None)  # noqa: E731
    h = 1.0 / n_steps
    q = z0.clone()
    tc = t.unsqueeze(-1)
    with torch.no_grad():
        for n in range(n_steps):
            tau = n * h
            k1 = tc * vel(tau * t, q)
            k2 = tc * vel((tau + h / 2) * t, q + h / 2 * k1)
            k3 = tc * vel((tau + h / 2) * t, q + h / 2 * k2)
            k4 = tc * vel((tau + h) * t, q + h * k3)
            q = q + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return q
