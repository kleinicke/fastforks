"""Interleaved sine and cosine features for box prompts and rectangular feature maps."""

from __future__ import annotations

import math

import torch


def sine_features(coords: torch.Tensor, width: int, temperature: float = 10000.0) -> torch.Tensor:
    """Append an even feature dimension, sharing each phase between its sine and cosine."""
    if width <= 0 or width % 2:
        msg = "Sine feature width must be positive and even"
        raise ValueError(msg)
    steps = torch.arange(0, width, 2, dtype=coords.dtype, device=coords.device)
    phase = coords[..., None] / (temperature ** (steps / width))
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


def grid_features(y: torch.Tensor, x: torch.Tensor, width: int, temperature: float = 10000.0) -> torch.Tensor:
    """Encode the two 1D axes once each, then broadcast to a row-first [H, W, 2 * width] grid."""
    h, w = y.shape[0], x.shape[0]
    features = sine_features(torch.cat((y, x)), width, temperature)
    rows = features[:h, None, :].expand(h, w, width)
    cols = features[None, h:, :].expand(h, w, width)
    return torch.cat((rows, cols), dim=-1)


def detr_position(h: int, w: int, d: int, device: torch.device, temperature: float) -> torch.Tensor:
    """DETR's normalized positions without a padding mask, [1, H * W, D] float32."""
    scale = 2 * math.pi
    y = torch.arange(1, h + 1, dtype=torch.float32, device=device) / (h + 1e-6) * scale
    x = torch.arange(1, w + 1, dtype=torch.float32, device=device) / (w + 1e-6) * scale
    return grid_features(y, x, d // 2, temperature).reshape(1, h * w, d)
