"""Shear (volume-preserving) flow map, the main SL-PINN model.

The map is a composition of alternating additive block shears on phase space
z = (x_vec, v_vec), x_vec, v_vec in R^s:

    x_vec <- x_vec + t * a_i(v_vec, t)         (drift-like layer)
    v_vec <- v_vec + t * b_i(x_vec, t)         (kick-like layer)

Each shear has a block-triangular Jacobian with identity diagonal blocks, so
its determinant is exactly one and the composition preserves volume. The
factor t gives Psi(0, z) = z, and the zero-initialised last layer of every
conditioner makes the map the identity at initialisation. Each layer is
inverted exactly by subtracting the same shift.

A single drift layer with a(v_vec, t) = -v_vec represents the free-streaming
map (x_vec - v_vec t, v_vec) in any dimension.
"""

from __future__ import annotations

import torch
from torch import nn

from .base import AxesEmbed, FlowMap, MLP, default_half_lengths


class _BlockShearLayer(nn.Module):
    """Additive update of one coordinate block conditioned on the other and t.

    target 0 updates the x-block (conditioning on v), target 1 updates the
    v-block (conditioning on x, through periodic features where periodic).
    """

    def __init__(self, target: int, space_dim: int, cond_half_lengths: list,
                 width: int, depth: int):
        super().__init__()
        self.target = target
        self.s = space_dim
        self.embed = AxesEmbed(cond_half_lengths)
        self.net = MLP(self.embed.out_dim + 1, self.s, width, depth,
                       zero_init_last=True)

    def _shift(self, t: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([self.embed(other), t.unsqueeze(-1)], dim=-1))

    def _shear(self, t: torch.Tensor, z: torch.Tensor, sign: float) -> torch.Tensor:
        # functional update (no in-place ops) so that torch.func transforms
        # compose with the model
        s = self.s
        x_block, v_block = z[:, :s], z[:, s:2 * s]
        other = v_block if self.target == 0 else x_block
        shift = sign * t.unsqueeze(-1) * self._shift(t, other)
        if self.target == 0:
            return torch.cat([x_block + shift, v_block], dim=-1)
        return torch.cat([x_block, v_block + shift], dim=-1)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self._shear(t, z, +1.0)

    def inverse(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self._shear(t, z, -1.0)


class SymplecticFlowMap(FlowMap):
    def __init__(self, dim: int, n_layers: int = 8, width: int = 64,
                 depth: int = 2, periodic_half_length: float | None = None,
                 space_dim: int | None = None,
                 periodic_half_lengths: list | None = None):
        super().__init__(dim)
        if space_dim is None:
            space_dim = max(1, dim // 2)
        if dim != 2 * space_dim:
            raise ValueError(f"dim={dim} incompatible with space_dim={space_dim}")
        if periodic_half_lengths is None:
            periodic_half_lengths = default_half_lengths(
                dim, space_dim, periodic_half_length)
        # drift layers (update x, conditioned on v) alternate with kick layers
        # (update v, conditioned on x); each conditioner embeds its own block
        # per axis, so the same layers cover phase space and the doubly
        # periodic (x, y) plane
        x_halves = periodic_half_lengths[:space_dim]
        v_halves = periodic_half_lengths[space_dim:2 * space_dim]
        layers = []
        for i in range(n_layers):
            target = i % 2
            cond = v_halves if target == 0 else x_halves
            layers.append(_BlockShearLayer(target, space_dim, cond, width, depth))
        self.layers = nn.ModuleList(layers)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            z = layer(t, z)
        return z

    def inverse(self, t: torch.Tensor, z0: torch.Tensor, **_) -> torch.Tensor:
        z = z0
        for layer in reversed(self.layers):
            z = layer.inverse(t, z)
        return z

    def logdet(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(t)
