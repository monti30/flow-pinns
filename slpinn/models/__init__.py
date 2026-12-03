from __future__ import annotations

from .base import FlowMap
from .duhamel import DuhamelQuadrature, ExactFlow
from .mlp import MLPFlowMap, VanillaPINN
from .symplectic import SymplecticFlowMap
from .windowed import WindowedFlow

MODEL_REGISTRY = {
    "symplectic": SymplecticFlowMap,
    "mlp": MLPFlowMap,
}


def make_flow_map(name: str, dim: int, periodic_half_length: float | None,
                  space_dim: int | None = None, **kwargs) -> FlowMap:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"unknown model '{name}'; choose from {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](dim=dim, periodic_half_length=periodic_half_length,
                                space_dim=space_dim, **kwargs)


__all__ = [
    "FlowMap", "SymplecticFlowMap", "MLPFlowMap", "VanillaPINN", "WindowedFlow",
    "DuhamelQuadrature", "ExactFlow", "MODEL_REGISTRY", "make_flow_map",
]
