"""MatAnyone's load options (read without PyTorch: the MLX and PyTorch runners share them)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[options]` (`process_video` arguments).

    Attributes:
        warmup: Copies of frame 0 run first (`n_warmup`).
        dilate: Mask dilation kernel side in pixels (`r_dilate`).
        erode: Mask erosion kernel side in pixels after the dilation (`r_erode`).
        cuda_graphs: Replay repeated one-image CUDA kernels forwards.
    """

    warmup: int
    dilate: int
    erode: int
    cuda_graphs: bool
