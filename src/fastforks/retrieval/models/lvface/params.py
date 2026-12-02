"""LVFace variant `params` (torch-free: the MLX runner reads it without importing PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Variant `params`.

    Attributes:
        size: Network input side (square).
        dim: Descriptor size.
        embed: Token width.
        depth: Transformer blocks.
        heads: Attention heads.
        cuda_graphs: Kernels replays the network from a CUDA graph per batch size.
    """

    size: int
    dim: int
    embed: int
    depth: int
    heads: int
    cuda_graphs: bool = True
