"""Real-ESRGAN's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params`."""

    scale: int  # output size / input size
    stages: int  # 2x upsampling stages, 2 in the release models; the input is pixel-unshuffled by 2^stages / scale
    num_block: int  # RRDB blocks: 23, 6 in the anime model
    num_feat: int  # trunk channels (64 in the release models)
    num_grow: int  # dense-block growth channels (32 in the release models)
    cuda_graphs: bool
