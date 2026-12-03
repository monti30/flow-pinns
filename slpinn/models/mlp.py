"""Unconstrained map and PINN baseline.

- MLPFlowMap: Psi_theta(t, z) = z + t * NN(t, z). Not volume preserving and
  not invertible analytically; its inverse uses the Newton solve of FlowMap.

- VanillaPINN: the PINN baseline, f_theta(t, z) = f0(z) + t * NN(t, z), with
  the initial condition imposed exactly. It is not a flow map and is trained
  on the scalar residual. `envelope` > 0 multiplies the correction by a
  Gaussian exp(-|v|^2 / (2 envelope)) in velocity.
"""

from __future__ import annotations

import torch
from torch import nn

from .base import AxesEmbed, FlowMap, MLP, default_half_lengths


def _phase_features(t: torch.Tensor, z: torch.Tensor,
                    embed: AxesEmbed) -> torch.Tensor:
    """[t, feat(z_1), ..., feat(z_d)], each axis raw or (sin, cos)."""
    return torch.cat([t.unsqueeze(-1), embed(z)], dim=-1)


class MLPFlowMap(FlowMap):
    def __init__(self, dim: int, width: int = 256, depth: int = 5,
                 periodic_half_length: float | None = None,
                 space_dim: int | None = None,
                 periodic_half_lengths: list | None = None):
        super().__init__(dim)
        self.space_dim = space_dim if space_dim is not None else max(1, dim // 2)
        if periodic_half_lengths is None:
            periodic_half_lengths = default_half_lengths(
                dim, self.space_dim, periodic_half_length)
        self.embed = AxesEmbed(periodic_half_lengths)
        self.net = MLP(1 + self.embed.out_dim, dim, width, depth,
                       zero_init_last=True)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h = _phase_features(t, z, self.embed)
        return z + t.unsqueeze(-1) * self.net(h)


class VanillaPINN(nn.Module):
    """Eulerian network f_theta(t, z); initial condition exact."""

    def __init__(self, dim: int, f0, width: int = 256, depth: int = 5,
                 periodic_half_length: float | None = None,
                 space_dim: int | None = None,
                 periodic_half_lengths: list | None = None,
                 envelope: float = 0.0):
        super().__init__()
        self.dim = dim
        self.envelope = envelope
        self.space_dim = space_dim if space_dim is not None else max(1, dim // 2)
        self.f0 = f0
        if periodic_half_lengths is None:
            periodic_half_lengths = default_half_lengths(
                dim, self.space_dim, periodic_half_length)
        self.embed = AxesEmbed(periodic_half_lengths)
        self.net = MLP(1 + self.embed.out_dim, 1, width, depth,
                       zero_init_last=True)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h = _phase_features(t, z, self.embed)
        corr = t * self.net(h).squeeze(-1)
        if self.envelope > 0 and self.dim == 2 * self.space_dim:
            corr = corr * torch.exp(-0.5 * z[:, self.space_dim:].pow(2).sum(-1)
                                    / self.envelope)
        return self.f0(z) + corr
