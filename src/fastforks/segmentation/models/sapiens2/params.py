"""The Sapiens2 constants and network shape, torch-free (`net` is the torch network, `mlx_net` the MLX one)."""

from __future__ import annotations

from dataclasses import dataclass

RMS_EPS = 1e-6  # fixed: nn.RMSNorm eps of every Sapiens2 norm
IN_EPS = 1e-5  # fixed: torch InstanceNorm2d default (SegHead norm)
PATCH = 16  # fixed: patch size of every Sapiens2 ViT
EXTRA_TOKENS = 9  # fixed: class token + 8 storage tokens in front of the patch tokens
MHSA_EDGE = 8  # fixed: the first and last 8 blocks use full multi-head attention, the others half the KV heads
KERNEL = 4  # fixed: SegHead deconv kernel (stride 2, padding 1)


@dataclass(frozen=True)
class Vit:
    """Backbone shape (shared by the Sapiens2 segmentation, pose and normal families)."""

    embed_dim: int
    depth: int
    num_heads: int
    grid: tuple[int, int]  # token grid of the network input (input size / 16)


@dataclass(frozen=True)
class Arch(Vit):
    """Network shape (card `[params]`)."""

    deconv: tuple[int, ...]  # decode head transposed-conv widths
    convs: tuple[int, ...]  # decode head 1 x 1 conv widths
    num_classes: int


def kv_heads(a: Vit, i: int) -> int:
    """KV heads of block `i`."""
    return a.num_heads if i < MHSA_EDGE or i >= a.depth - MHSA_EDGE else a.num_heads // 2


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` (the network shape and its 1024 x 768 input grid)."""
