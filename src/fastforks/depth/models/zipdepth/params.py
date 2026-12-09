"""ZipDepth options and the network size: torch-free (the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass

from fastforks._core.netsize import check_network_size

MULTIPLE = 32  # fixed: the encoder's total stride


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    dims: tuple[int, ...]  # encoder channels per stage
    depths: tuple[int, ...]  # RepVGG blocks per stage
    dec_ch: int  # decoder width
    half_dec_ch: int  # width of the half-resolution decoder stage
    unfold: bool  # convex x2 upsampling by unfolding (False: the unfold-free blend of the NPU variant)
    short_side: int  # target length of the shorter side of the network input
    cuda_graphs: bool = True  # kernels: replay the call from a CUDA graph per input shape


def network_size(h: int, w: int, short_side: int) -> tuple[int, int]:
    """Upstream `_compute_target_size`: the shorter side scaled to `short_side`, both rounded to multiples of 32."""
    s = short_side / min(h, w)
    nh, nw = (max(MULTIPLE, round(x * s / MULTIPLE) * MULTIPLE) for x in (h, w))
    return check_network_size(h, w, nh, nw)
