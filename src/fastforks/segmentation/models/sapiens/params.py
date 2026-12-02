"""The Sapiens constants and network shape, torch-free (`net` is the torch network, `mlx_net` the MLX one)."""

from __future__ import annotations

from dataclasses import dataclass

LN_EPS = 1e-6  # fixed: mmpretrain VisionTransformer norm_cfg eps of the Sapiens configs
IN_EPS = 1e-5  # fixed: torch InstanceNorm2d default (VitHead norm_cfg IN)
PATCH = 16  # fixed: patch size of every Sapiens ViT
KERNEL = 4  # fixed: VitHead deconv kernel (stride 2, padding 1)
STAGES = 3  # fixed: deconv and 1 x 1 conv layers of the seg configs (each Sequential holds conv, norm, act)


@dataclass(frozen=True)
class Arch:
    """Network shape (card `[params]`)."""

    embed_dim: int
    depth: int
    num_heads: int
    grid: tuple[int, int]  # position-table grid (input size / 16)
    channels: int  # decode head width
    num_classes: int


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` (the network shape; the input size is the position table's grid x 16)."""

    stream: bool = False
