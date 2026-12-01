"""M-LSD's card parameters (no torch: the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["TOPK", "Params"]

TOPK = 200  # fixed: upstream pred_lines: deccode_output_score_and_ptss(outputs, 200, 3)


@dataclass(frozen=True)
class Params:
    """Card `[params]` + `[options]`.

    Attributes:
        short_side: The short side of the network input (controlnet_aux detect resolution; rounded to a multiple of 64).
        thr_v: Center score threshold (kept if above).
        thr_d: Segment length threshold in half-resolution pixels (kept if above).
        cuda_graphs: Kernels replays the network and the line decoding from a CUDA graph for small repeated shapes.
    """

    short_side: int
    thr_v: float
    thr_d: float
    cuda_graphs: bool = True
