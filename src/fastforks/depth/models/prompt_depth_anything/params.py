"""Prompt Depth Anything parameters and the network size: torch-free (the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass

PATCH = 14  # fixed: the DINOv2 ViT-*/14 patch; upstream hard-codes it in `load_image`
EPS = 1e-6  # fixed: a constant prompt would divide by zero in upstream's min / max scaling


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    arch: str  # "vits" or "vitl"
    max_size: int  # longest network side, rounded down to a multiple of 14
    cuda_graphs: bool


def network_size(h: int, w: int, max_size: int) -> tuple[int, int]:
    """Upstream `load_image`: shrink so that the longer side is `max_size // 14 * 14`; each side rounds down to 14."""
    m = max(max_size // PATCH, 1) * PATCH
    s = min(1.0, m / max(h, w))
    return max(int(h * s) // PATCH, 1) * PATCH, max(int(w * s) // PATCH, 1) * PATCH
