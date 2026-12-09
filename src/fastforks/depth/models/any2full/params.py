"""Any2Full options and the network size: torch-free (the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass

from fastforks._core.netsize import check_network_size

PATCH = 14  # fixed: the DINOv2 ViT-*/14 patch


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    arch: str  # "vits", "vitb" or "vitl"
    short_side: int  # upstream resize_lower_size: the shorter network side is at least this
    cuda_graphs: bool  # option: kernels replays CUDA graphs for repeated input shapes


def network_size(h: int, w: int, short_side: int) -> tuple[int, int]:
    """Upstream `resize_to_multiple`: scale so the shorter side reaches `short_side`, round both sides up to 14."""
    s = max(short_side / h, short_side / w)
    nh, nw = (int(((x * s + PATCH - 1) // PATCH) * PATCH) for x in (h, w))
    return check_network_size(h, w, nh, nw)
