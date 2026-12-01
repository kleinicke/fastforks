"""Real-ESRGAN's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params`."""

    scale: int  # 4, 2 or 1 (x2 / x1: the input is pixel-unshuffled by 2 / 4)
    num_block: int  # RRDB blocks: 23, 6 in the anime model
    num_feat: int  # trunk channels (64 in the release models)
    num_grow: int  # dense-block growth channels (32 in the release models)
    cuda_graphs: bool
