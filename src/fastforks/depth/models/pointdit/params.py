"""PointDiT sizes, constants and the input size: torch-free (the MLX runner and `mlx_net` import them)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PATCH = 16  # fixed: patch size of every released model
GRID = 32  # fixed: the position-embedding grid (512 px training)
HEAD = 64  # fixed: head width
EPS = 1e-6  # fixed: upstream RMSNorm eps
LN_EPS = 1e-5  # fixed: the DINOv3 final LayerNorm eps ("layernormbf16")
FREQ = 256  # fixed: timestep frequency embedding size
THETA = 10000.0  # fixed: RoPE and timestep base


@dataclass(frozen=True)
class Config:
    """One PointDiT size."""

    depth: int
    hidden: int
    heads: int
    enc_depth: int  # DINOv3 blocks
    enc_hidden: int


CONFIGS = {
    "b": Config(12, 768, 12, 12, 768),  # PointDiT-B/16 on DINOv3 ViT-B/16
    "l": Config(24, 1024, 16, 24, 1024),  # PointDiT-L/16 on DINOv3 ViT-L/16
}


def encoder_layers(cfg: Config) -> tuple[int, ...]:
    """The HF `hidden_states` indices of upstream's 4 equally spaced DINOv3 blocks (`int((i + 1) * depth / 4) - 1`)."""
    return tuple(int((i + 1) * cfg.enc_depth / 4) for i in range(4))


def half_perm(heads: int) -> np.ndarray:
    """Row order of one q (or k) projection: per head, interleaved pairs -> rotate-half layout."""
    d = np.arange(HEAD)
    head = np.concatenate([d[0::2], d[1::2]])  # new dim j <- old 2j, new dim j + 32 <- old 2j + 1
    return (np.arange(heads)[:, None] * HEAD + head[None]).reshape(-1)


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    arch: str  # "b" or "l"
    encoder: str  # fastforks.features DINOv3 id
    tokens: int  # target token count of the resize (upstream: (img_size / 16)^2)
    steps: int  # Euler steps (upstream eval: 3)
    stream: bool  # stage backbone blocks once per image and denoiser blocks once per Euler step


def network_size(h: int, w: int, tokens: int) -> tuple[int, int]:
    """Upstream's wild-image size: aspect kept, sides rounded to multiples of 16, about `tokens` patches."""
    f = (tokens * PATCH**2 / (h * w)) ** 0.5
    return max(PATCH, round(h * f / PATCH) * PATCH), max(PATCH, round(w * f / PATCH) * PATCH)
