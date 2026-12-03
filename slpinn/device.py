"""Device and dtype policy: networks in float32, reference solvers in
float64 where the device supports it."""

from __future__ import annotations

import torch


def pick_device(preferred: str | None = None) -> torch.device:
    """Return the best available device: cuda > mps > cpu.

    `preferred` (e.g. "cuda:1", "cpu") overrides autodetection; it raises if
    the requested backend is unavailable rather than silently falling back.
    """
    if preferred is not None:
        dev = torch.device(preferred)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device cuda requested but CUDA is not available")
        if dev.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("device mps requested but MPS is not available")
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_dtype(device: torch.device) -> torch.dtype:
    """float32 for the networks (MPS has no float64)."""
    return torch.float32


def solver_dtype(device: torch.device) -> torch.dtype:
    """Highest precision the device supports, for the reference solver."""
    return torch.float32 if device.type == "mps" else torch.float64
