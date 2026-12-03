"""Test problems: domain, initial condition, phase velocity.

A Problem bundles what the trainer, the reference solvers and the evaluation
need. The phase-space layout is z = [x_1..x_s, v_1..v_s] (dim = 2s), except
the 1D transport problems (dim = 1), and the PDE reads

    d_t f + u(t, z) . grad_z f = rate(t, z) f + forcing(t, z).

- `f0(z)`: initial condition, batched tensor ops only (functorch-safe).
- `phase_velocity(t, z, E)`: the transport field u; E is the per-sample
  self-consistent field (None for a prescribed velocity).
- `has_field`: E is self-consistent, from Poisson ("vlasov_poisson") or from
  the vorticity ("guiding_center", u = grad^perp psi, -Lap psi = f).
- `external_field(t, x)`: a prescribed force, used by `phase_velocity`, by the
  reference solvers and by the diagnostics. Exclusive with `has_field`.
- `moment_source`: nonlinear BGK, relaxation nu (M[f] - f) towards the local
  Maxwellian of the moments of f (rate = -relax_nu, the forcing nu M[f] is
  built from a moment table).

Every spatial coordinate is periodic on [x_lo, x_hi) and every velocity
coordinate lives on [v_lo, v_hi], unless `periodic_axes` says otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


@dataclass
class Problem:
    name: str
    dim: int
    t_final: float
    x_lo: float
    x_hi: float
    f0: Callable[[torch.Tensor], torch.Tensor]
    phase_velocity: Callable  # (t [N], z [N,d], E [N]|None) -> [N,d]
    v_lo: float = 0.0
    v_hi: float = 0.0
    space_dim: int = 1
    has_field: bool = False
    external_field: Optional[Callable] = None   # (t [N], x [N,s]) -> [N] or [N,s]
    periodic_axes: Optional[tuple] = None
    field_kind: str = "vlasov_poisson"          # | "guiding_center"
    rate: Optional[Callable] = None             # (t [N], z [N,d]) -> [N]
    forcing: Optional[Callable] = None          # (t [N], z [N,d]) -> [N]
    # the rate is not a constant: the Duhamel quadrature integrates it along
    # the characteristic instead of using exp(-nu (t - s))
    variable_rate: bool = False
    moment_source: bool = False
    relax_nu: float = 0.0
    # (n, alpha, device, dtype, generator) -> z0 [n, d] with density ~ f0^alpha;
    # needed by the push-forward collocation sampler
    sample_f0: Optional[Callable] = None
    map_exact: Optional[Callable] = None          # (t [N], z [N,d]) -> z0
    map_inverse_exact: Optional[Callable] = None  # forward characteristic map
    notes: str = ""
    plot_times: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.has_field and self.external_field is not None:
            raise ValueError(f"problem '{self.name}': has_field and "
                             "external_field are mutually exclusive")
        if self.field_kind not in ("vlasov_poisson", "guiding_center"):
            raise ValueError(f"problem '{self.name}': unknown field_kind "
                             f"{self.field_kind!r}")
        if self.field_kind == "guiding_center" and self.dim != 2:
            raise ValueError("guiding_center coupling is a 2D (x, y) problem")
        if self.moment_source and (self.space_dim != 1 or self.rate is None
                                   or self.relax_nu <= 0):
            raise ValueError(f"problem '{self.name}': moment_source (BGK) needs "
                             "space_dim 1, rate=-relax_nu and relax_nu > 0")
        if self.periodic_axes is not None and len(self.periodic_axes) != self.dim:
            raise ValueError(f"problem '{self.name}': periodic_axes needs "
                             f"{self.dim} entries")

    @property
    def has_source(self) -> bool:
        return self.rate is not None or self.forcing is not None

    def axis_periodic(self) -> tuple:
        """Per-axis periodicity flags (default: x-block periodic, v not)."""
        if self.periodic_axes is not None:
            return tuple(bool(p) for p in self.periodic_axes)
        if self.dim == 1:
            return (True,)
        return (True,) * self.space_dim + (False,) * (self.dim - self.space_dim)

    def axis_lengths(self) -> list[float]:
        lo, hi = self.domain_lo(), self.domain_hi()
        return [h - l for l, h in zip(lo, hi)]

    def axis_half_lengths(self) -> list:
        """Half-period per axis for (sin, cos) features; None if not periodic."""
        return [0.5 * L if p else None
                for L, p in zip(self.axis_lengths(), self.axis_periodic())]

    @property
    def length(self) -> float:
        return self.x_hi - self.x_lo

    @property
    def periodic_half_length(self) -> float:
        return 0.5 * self.length

    def domain_lo(self) -> list[float]:
        if self.dim == 1:
            return [self.x_lo]
        return [self.x_lo] * self.space_dim + [self.v_lo] * self.space_dim

    def domain_hi(self) -> list[float]:
        if self.dim == 1:
            return [self.x_hi]
        return [self.x_hi] * self.space_dim + [self.v_hi] * self.space_dim


def _wrap(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Wrap a coordinate into [lo, hi), so that f0(Psi) stays correct when the
    learned (unwrapped) map sends a foot across the periodic boundary."""
    return torch.remainder(x - lo, hi - lo) + lo


def _vlasov_velocity(t, z, E):
    return torch.stack([z[:, 1], E], dim=-1)


def _von_mises(x, center: float = 0.0, kappa: float = 4.0):
    """Periodic bump exp(kappa (cos(x - c) - 1)), peak 1."""
    return torch.exp(kappa * (torch.cos(x - center) - 1.0))


def _varspeed(eps: float):
    """a(x) = 1 + eps sin x and its derivative."""
    def a(x):
        return 1.0 + eps * torch.sin(x)

    def da(x):
        return eps * torch.cos(x)
    return a, da


# ---------------------------------------------------------------------------
# prescribed velocity
# ---------------------------------------------------------------------------

def _varadv(eps: float = 0.5, t_final: float = 4.0) -> Problem:
    """f_t + a(x) f_x = 0 on [-pi, pi), a = 1 + eps sin x.

    The characteristics compress where a is slow and stretch where it is
    fast; the map is not volume preserving (dPsi/dx = a(Psi)/a(x)), so the
    unconstrained map is used.
    """
    a, _ = _varspeed(eps)

    def f0(z):
        return _von_mises(z[:, 0], 0.0, 4.0)

    def velocity(t, z, E=None):
        return a(z[:, 0]).unsqueeze(-1)

    return Problem(
        name="varadv", dim=1, t_final=t_final, x_lo=-math.pi, x_hi=math.pi,
        f0=f0, phase_velocity=velocity,
        notes=f"1D variable advection a=1+{eps}sin x",
        plot_times=[0.0, 1.0, 2.0, 3.0, 4.0],
    )


def _pendulum(center=(0.0, 1.2), sigma: float = 0.3, t_final: float = 15.0
              ) -> Problem:
    """Liouville equation of the pendulum, f_t + v f_x - sin(x) f_v = 0.

    The period of the orbits depends on their amplitude, so the Gaussian is
    wound into a spiral with thinner and thinner arms.
    """
    cx, cv = center

    def f0(z):
        x = _wrap(z[:, 0], -math.pi, math.pi)
        return torch.exp(-0.5 * ((x - cx) ** 2 + (z[:, 1] - cv) ** 2) / sigma ** 2)

    def external_field(t, x):
        return -torch.sin(x[:, 0]) if x.dim() == 2 else -torch.sin(x)

    def velocity(t, z, E=None):
        return torch.stack([z[:, 1], -torch.sin(z[:, 0])], dim=-1)

    return Problem(
        name="pendulum", dim=2, t_final=t_final,
        x_lo=-math.pi, x_hi=math.pi, v_lo=-3.5, v_hi=3.5,
        f0=f0, phase_velocity=velocity, external_field=external_field,
        notes=f"pendulum, Gaussian at {center}, sigma={sigma}, T={t_final}",
        plot_times=[0.0, 5.0, 10.0, t_final],
    )


# ---------------------------------------------------------------------------
# self-consistent velocity
# ---------------------------------------------------------------------------

def _landau_k05(alpha: float = 0.1, t_final: float = 20.0) -> Problem:
    """Landau damping, f0 = M(v)(1 + alpha cos(x/2)) on [0, 4pi) x [-6, 6]."""
    k = 0.5

    def f0(z):
        return _INV_SQRT_2PI * torch.exp(-0.5 * z[:, 1] ** 2) \
            * (1.0 + alpha * torch.cos(k * z[:, 0]))

    return Problem(
        name="landau_k05", dim=2, t_final=t_final,
        x_lo=0.0, x_hi=4.0 * math.pi, v_lo=-6.0, v_hi=6.0,
        f0=f0, phase_velocity=_vlasov_velocity, has_field=True,
        notes=f"Landau damping k=0.5, alpha={alpha}",
        plot_times=[0.0, 5.0, 10.0, 15.0, t_final],
    )


def _two_stream(alpha: float = 0.05, k: float = 0.5, t_final: float = 25.0,
                v_max: float = 8.0) -> Problem:
    """Two-stream instability (Filbet & Sonnendruecker 2003),
    f0 = v^2 M(v) (1 + alpha cos k x), x in [0, 2pi/k)."""
    L = 2.0 * math.pi / k

    def f0(z):
        v = z[:, 1]
        return (_INV_SQRT_2PI * v ** 2 * torch.exp(-0.5 * v ** 2)
                * (1.0 + alpha * torch.cos(k * z[:, 0])))

    return Problem(
        name="two_stream", dim=2, t_final=t_final,
        x_lo=0.0, x_hi=L, v_lo=-v_max, v_hi=v_max,
        f0=f0, phase_velocity=_vlasov_velocity, has_field=True,
        notes=f"two-stream instability, alpha={alpha}, k={k}, T={t_final}",
        plot_times=[0.0, 10.0, 15.0, 20.0, t_final],
    )


def _guiding_center(eps: float = 0.015, k: float = 0.5,
                    t_final: float = 20.0) -> Problem:
    """Guiding-centre model / 2D Euler, Kelvin-Helmholtz instability:

        omega_t + u . grad omega = 0,  u = grad^perp psi,  -Lap psi = omega

    on [0, 4pi) x [0, 2pi), doubly periodic, omega0 = sin y + eps cos(k x)
    (Crouseilles, Mehrenberger & Sonnendruecker 2010). The (x, y) plane
    takes the (x, v) slots of the phase-space layout.
    """
    def f0(z):
        return torch.sin(z[:, 1]) + eps * torch.cos(k * z[:, 0])

    def velocity(t, z, u):  # u: [N, 2] velocity from the vorticity
        return u

    return Problem(
        name="guiding_center", dim=2, space_dim=1, t_final=t_final,
        x_lo=0.0, x_hi=4.0 * math.pi, v_lo=0.0, v_hi=2.0 * math.pi,
        periodic_axes=(True, True), has_field=True,
        field_kind="guiding_center",
        f0=f0, phase_velocity=velocity,
        notes=f"guiding-centre KH, eps={eps}, k={k}, T={t_final}",
        plot_times=[0.0, 0.25 * t_final, 0.5 * t_final, 0.75 * t_final, t_final],
    )


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------

def _advreact(eps: float = 0.5, sigma: float = 0.5, g_amp: float = 0.3,
              t_final: float = 4.0) -> Problem:
    """f_t + a(x) f_x = -sigma (1 + cos x) f + g_amp vm(x + pi/2),
    with the velocity and initial condition of `varadv`."""
    a, _ = _varspeed(eps)

    def f0(z):
        return _von_mises(z[:, 0], 0.0, 4.0)

    def velocity(t, z, E=None):
        return a(z[:, 0]).unsqueeze(-1)

    def rate(t, z):
        return -sigma * (1.0 + torch.cos(z[:, 0]))

    def forcing(t, z):
        return g_amp * _von_mises(z[:, 0], -0.5 * math.pi, 8.0)

    return Problem(
        name="advreact", dim=1, t_final=t_final, x_lo=-math.pi, x_hi=math.pi,
        f0=f0, phase_velocity=velocity, rate=rate, forcing=forcing,
        variable_rate=True,
        notes=f"advection-reaction, a=1+{eps}sin x, decay {sigma}(1+cos x), "
              f"source {g_amp}",
        plot_times=[0.0, 1.0, 2.0, 3.0, 4.0],
    )


def _free_velocity_1d(t, z, E=None):
    return torch.stack([z[:, 1], torch.zeros_like(z[:, 1])], dim=-1)


def _bgk_shock(nu: float = 20.0, rho_l: float = 1.0, rho_r: float = 0.125,
               T_l: float = 1.0, T_r: float = 0.8, delta: float = 0.1,
               t_final: float = 0.5, v_max: float = 8.0) -> Problem:
    """Periodic shock tube for the BGK equation f_t + v f_x = nu (M[f] - f)
    on [-pi, pi) x [-v_max, v_max]. Maxwellian at rest, dense state on
    |x| < pi/2 and light state outside, joined by tanh layers of width delta.
    One velocity dimension: M = rho / sqrt(2 pi T) exp(-(v - u)^2 / (2 T)),
    whose fluid limit is the Euler system with gamma = 3."""
    def shape(x):
        return 0.5 * (torch.tanh((x + 0.5 * math.pi) / delta)
                      - torch.tanh((x - 0.5 * math.pi) / delta))

    def rho0(x):
        return rho_r + (rho_l - rho_r) * shape(x)

    def T0(x):
        return T_r + (T_l - T_r) * shape(x)

    def f0(z):
        x, v = z[:, 0], z[:, 1]
        T = T0(x)
        return rho0(x) * torch.exp(-0.5 * v ** 2 / T) / torch.sqrt(2 * math.pi * T)

    return Problem(
        name="bgk_shock", dim=2, space_dim=1, t_final=t_final,
        x_lo=-math.pi, x_hi=math.pi, v_lo=-v_max, v_hi=v_max,
        f0=f0, phase_velocity=_free_velocity_1d,
        rate=lambda t, z: torch.full_like(t, -nu),
        moment_source=True, relax_nu=nu,
        map_exact=lambda t, z: torch.stack([z[:, 0] - z[:, 1] * t, z[:, 1]], -1),
        map_inverse_exact=lambda t, z: torch.stack([z[:, 0] + z[:, 1] * t,
                                                    z[:, 1]], -1),
        notes=f"BGK shock tube, nu={nu}, rho {rho_l}/{rho_r}, T {T_l}/{T_r}, "
              f"delta={delta}, T={t_final}",
        plot_times=[0.0, 0.25 * t_final, 0.5 * t_final, 0.75 * t_final, t_final],
    )


# ---------------------------------------------------------------------------
# high dimension: prescribed field of plane waves
# ---------------------------------------------------------------------------

def _pendulum_3d(center=(0.0, 1.2), sigma: float = 0.3, t_final: float = 15.0
                 ) -> Problem:
    """Separable 3D3V pendulum, f_t + v . grad_x f - sin(x) . grad_v f = 0,
    f0 = prod_i g(x_i, v_i) with g the Gaussian of `pendulum`. The exact
    solution is the product of three solutions of the pendulum problem."""
    cx, cv = center

    def g(x, v):
        x = _wrap(x, -math.pi, math.pi)
        return torch.exp(-0.5 * ((x - cx) ** 2 + (v - cv) ** 2) / sigma ** 2)

    def f0(z):
        return g(z[:, 0], z[:, 3]) * g(z[:, 1], z[:, 4]) * g(z[:, 2], z[:, 5])

    def external_field(t, x):
        return -torch.sin(x)

    def velocity(t, z, E=None):
        return torch.cat([z[:, 3:6], -torch.sin(z[:, :3])], dim=-1)

    return Problem(
        name="pendulum_3d", dim=6, space_dim=3, t_final=t_final,
        x_lo=-math.pi, x_hi=math.pi, v_lo=-3.5, v_hi=3.5,
        f0=f0, phase_velocity=velocity, external_field=external_field,
        notes=f"3D3V separable pendulum, Gaussian at {center}, sigma={sigma}, "
              f"T={t_final}",
        plot_times=[0.0, 5.0, 10.0, t_final],
    )


def _multiwave(space_dim: int, waves, center=(0.0, 1.2), sigma: float = 0.3,
               t_final: float = 15.0, v_max: float = 3.5,
               name: str | None = None) -> Problem:
    """Vlasov equation with a prescribed field of plane waves,

        f_t + v . grad_x f + E(t, x) . grad_v f = 0,
        E(t, x) = - sum_m a_m k_m sin(k_m . x - omega_m t),

    on [-pi, pi)^s x [-v_max, v_max]^s. `waves` is a list of (k_m, a_m,
    omega_m) with integer wave vectors. f0 is the product of the pendulum
    Gaussians. The axis-aligned unit waves alone give a product of pendulum
    solutions; an oblique wave couples the planes. There is no closed form:
    `solvers.characteristics.trace_back` gives the pointwise reference.
    """
    s = space_dim
    cx, cv = center
    for kv_, _, _ in waves:
        if len(kv_) != s or any(float(q) != round(float(q)) for q in kv_):
            raise ValueError(f"wave vector {kv_} must have {s} integer entries")
    k_list = [[float(q) for q in w[0]] for w in waves]
    a_list = [float(w[1]) for w in waves]
    w_list = [float(w[2]) for w in waves]

    def f0(z):
        r2 = 0.0
        for i in range(s):
            x = _wrap(z[:, i], -math.pi, math.pi)
            r2 = r2 + (x - cx) ** 2 + (z[:, s + i] - cv) ** 2
        return torch.exp(-0.5 * r2 / sigma ** 2)

    def sample_f0(n, alpha=1.0, device=None, dtype=torch.float32,
                  generator=None):
        # f0^alpha is a Gaussian of standard deviation sigma / sqrt(alpha)
        mu = torch.tensor([cx] * s + [cv] * s, device=device, dtype=dtype)
        return mu + (sigma / math.sqrt(alpha)) * torch.randn(
            n, 2 * s, device=device, dtype=dtype, generator=generator)

    def external_field(t, x):
        K = torch.tensor(k_list, dtype=x.dtype, device=x.device)      # [M, s]
        a = torch.tensor(a_list, dtype=x.dtype, device=x.device)
        om = torch.tensor(w_list, dtype=x.dtype, device=x.device)
        phase = x @ K.T - t.unsqueeze(-1) * om                        # [N, M]
        return -(torch.sin(phase) * a) @ K                            # [N, s]

    def velocity(t, z, E=None):
        return torch.cat([z[:, s:2 * s], external_field(t, z[:, :s])], dim=-1)

    desc = ", ".join(f"k={tuple(int(q) for q in k)} a={a:g} w={w:g}"
                     for k, a, w in zip(k_list, a_list, w_list))
    return Problem(
        name=name or f"multiwave_{s}d", dim=2 * s, space_dim=s, t_final=t_final,
        x_lo=-math.pi, x_hi=math.pi, v_lo=-v_max, v_hi=v_max,
        f0=f0, phase_velocity=velocity, external_field=external_field,
        sample_f0=sample_f0,
        notes=f"{s}D-{s}V plane waves [{desc}], Gaussian at {center}, "
              f"sigma={sigma}, T={t_final}",
        plot_times=[0.0, 0.25 * t_final, 0.5 * t_final, 0.75 * t_final, t_final],
    )


def _multiwave_2d(eps: float = 0.3, omega3: float = 0.0, t_final: float = 15.0,
                  center=(0.0, 1.2), sigma: float = 0.3,
                  v_max: float = 3.5) -> Problem:
    """d = 4: waves k = (1, 0), (0, 1) and the oblique wave (1, 1) of
    amplitude eps and frequency omega3."""
    waves = [((1, 0), 1.0, 0.0), ((0, 1), 1.0, 0.0), ((1, 1), eps, omega3)]
    return _multiwave(2, waves, center=center, sigma=sigma, t_final=t_final,
                      v_max=v_max, name="multiwave_2d")


def _multiwave_3d(eps: float = 0.8, omega3: float = 1.0, t_final: float = 15.0,
                  center=(0.0, 1.2), sigma: float = 0.3,
                  v_max: float = 3.5) -> Problem:
    """d = 6: waves k = e_1, e_2, e_3 and the oblique wave (1, 1, 1) of
    amplitude eps and frequency omega3. eps = 0 is `pendulum_3d`."""
    waves = [((1, 0, 0), 1.0, 0.0), ((0, 1, 0), 1.0, 0.0), ((0, 0, 1), 1.0, 0.0),
             ((1, 1, 1), eps, omega3)]
    return _multiwave(3, waves, center=center, sigma=sigma, t_final=t_final,
                      v_max=v_max, name="multiwave_3d")


PROBLEMS = {
    "varadv": _varadv,
    "pendulum": _pendulum,
    "landau_k05": _landau_k05,
    "two_stream": _two_stream,
    "guiding_center": _guiding_center,
    "advreact": _advreact,
    "bgk_shock": _bgk_shock,
    "multiwave_2d": _multiwave_2d,
    "multiwave_3d": _multiwave_3d,
    "pendulum_3d": _pendulum_3d,
}


def make_problem(name: str, **kwargs) -> Problem:
    if name not in PROBLEMS:
        raise ValueError(f"unknown problem '{name}'; choose from {sorted(PROBLEMS)}")
    return PROBLEMS[name](**kwargs)
