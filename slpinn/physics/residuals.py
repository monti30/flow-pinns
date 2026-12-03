"""Characteristic residuals, computed with forward-mode autodiff.

The transport equation along the phase velocity u(t, z) says that the
material derivative vanishes. Applied to the inverse map (vector residual,
SL-PINN) or to the distribution itself (scalar residual, PINN baseline):

    R_vec(t, z) = d/dt Psi + u . grad_z Psi          in R^d
    R_scl(t, z) = d/dt f   + u . grad_z f            in R

Both are one jvp call (directional derivative along (1, u)), and the result
stays in the autograd graph for the parameter gradients.
"""

from __future__ import annotations

import torch


def reconstruct_f(model, f0):
    """Return f_fn(t, z) = f0(Psi(t, z)), or the model's own `density`
    (Duhamel quadrature: f0(Psi) e^A + source integral)."""
    if hasattr(model, "density"):
        return model.density

    def f_fn(t, z):
        return f0(model(t, z))
    return f_fn


def _jvp_along_flow(fn, t: torch.Tensor, z: torch.Tensor,
                    velocity: torch.Tensor):
    """Directional derivative of fn(t, z) along (dt, dz) = (1, velocity)."""
    _, tangent = torch.func.jvp(fn, (t, z), (torch.ones_like(t), velocity))
    return tangent


def vector_residual(model, t: torch.Tensor, z: torch.Tensor,
                    velocity: torch.Tensor) -> torch.Tensor:
    """[N, d] residual of the characteristic equation for the inverse map."""
    return _jvp_along_flow(lambda t_, z_: model(t_, z_), t, z, velocity)


def scalar_residual(f_fn, t: torch.Tensor, z: torch.Tensor,
                    velocity: torch.Tensor) -> torch.Tensor:
    """[N] residual of the transport equation for the reconstructed f."""
    return _jvp_along_flow(f_fn, t, z, velocity)


def source_terms(rate, forcing, t, z, f):
    """S(t,z) f + g(t,z) (zeros when the problem has no source)."""
    out = torch.zeros_like(f)
    if rate is not None:
        out = out + rate(t, z) * f
    if forcing is not None:
        out = out + forcing(t, z)
    return out


def transport_residual(f_fn, t: torch.Tensor, z: torch.Tensor,
                       velocity: torch.Tensor, rate=None, forcing=None
                       ) -> torch.Tensor:
    """[N] residual of d_t f + u.grad f - (S f + g), the scalar residual with
    a linear source (f itself comes out of the same jvp call)."""
    f, df = torch.func.jvp(f_fn, (t, z), (torch.ones_like(t), velocity))
    return df - source_terms(rate, forcing, t, z, f)
