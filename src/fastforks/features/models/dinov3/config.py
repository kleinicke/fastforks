"""DINOv3 sizes and the RoPE table: no torch (the MLX runner and its engine import this, not `net`)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PATCH = 16
REGISTERS = 4


@dataclass(frozen=True)
class Config:
    """The `config.json` entries that differ between the sizes."""

    hidden_size: int
    num_heads: int
    num_layers: int
    intermediate_size: int
    gated: bool  # gated SiLU MLP (ViT-H+) instead of GELU
    rope_theta: float = 100.0
    eps: float = 1e-5
    images: bool = True  # False: a transformer on given tokens, no embeddings
    key_bias: bool = False


CONFIGS = {
    "vits16": Config(384, 6, 12, 1536, gated=False),
    "vitb16": Config(768, 12, 12, 3072, gated=False),
    "vitl16": Config(1024, 16, 24, 4096, gated=False),
    "vith16plus": Config(1280, 20, 32, 5120, gated=True),
    # RoMa v2: its descriptor (ViT-L up to the last layer it reads) and its matcher
    "vitl16-18": Config(1024, 16, 18, 4096, gated=False),
    "vitb16-tokens": Config(768, 12, 12, 3072, gated=False, eps=1e-6, images=False, key_bias=True),
}


def rope_table_host(
    h: int, w: int, head_dim: int, theta: float, periods: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """float32 `(cos, sin)` `[h * w, head_dim]` of an `h x w` patch grid: `net.rope_table` in NumPy."""
    ch = np.arange(0.5, h, dtype=np.float32) / np.float32(h)
    cw = np.arange(0.5, w, dtype=np.float32) / np.float32(w)
    gy, gx = np.meshgrid(ch, cw, indexing="ij")
    coords = (2.0 * np.stack([gy, gx], -1).reshape(h * w, 2) - 1.0).astype(np.float32)
    ang = np.float32(2 * math.pi) * coords[:, :, None]
    if periods is None:
        ang = ang * (1 / np.float32(theta) ** np.arange(0, 1, 4 / head_dim, dtype=np.float32)).astype(np.float32)
    else:
        ang = ang / periods.astype(np.float32)
    ang = np.tile(ang.reshape(h * w, -1), 2)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
