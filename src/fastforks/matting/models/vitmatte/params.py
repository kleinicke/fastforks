"""ViTMatte options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Variant `params`.

    Attributes:
        hidden_size: Backbone width (S: 384, B: 768).
        num_heads: Attention heads (head dim 64).
        cuda_graphs: Replay small, repeated CUDA kernels forwards.
    """

    hidden_size: int
    num_heads: int
    cuda_graphs: bool
