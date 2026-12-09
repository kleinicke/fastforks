"""The test-time input size rules of the segmentation families (no torch)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastforks._core.netsize import check_network_size

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["eomt_windows", "target_size"]


def target_size(h: int, w: int, rule: Sequence[Any]) -> tuple[int, int]:
    """Network input size of an `h x w` image.

    Args:
        h: Image height.
        w: Image width.
        rule: `("mmseg", long, short)`: largest scale that fits `long x short` (mmcv `rescale` with `keep_ratio`);
            `("short", short, max_long)`: shorter side to `short`, unless the longer side then exceeds `max_long`
            (detectron2 `ResizeShortestEdge`). Sizes are rounded as both do (`int(x + 0.5)`);
            `("eomt", short)`: shorter side to `short`, sizes rounded with Python `round` (EoMT
            `scale_img_size_semantic`); `("fixed", h, w)`: that size whatever the aspect ratio (the Hugging Face
            `SegformerImageProcessor` of fine-tuned SegFormer checkpoints).
    """
    kind = rule[0]
    if kind == "fixed":
        return int(rule[1]), int(rule[2])
    if kind == "mmseg":
        s = min(rule[1] / max(h, w), rule[2] / min(h, w))
    elif kind == "short":
        s = rule[1] / min(h, w)
        if max(h, w) * s > rule[2]:
            s = rule[2] / max(h, w)
    elif kind == "eomt":
        s = rule[1] / min(h, w)
        return check_network_size(h, w, round(h * s), round(w * s))
    else:
        msg = f"unknown resize rule {kind!r}"
        raise ValueError(msg)
    return check_network_size(h, w, int(h * s + 0.5), int(w * s + 0.5))


def eomt_windows(length: int, crop: int) -> list[int]:
    """EoMT window starts along one axis: `ceil(length / crop)` windows, overlap spread evenly (`int` of the start)."""
    if length <= crop:
        return [0]
    n = -(-length // crop)
    overlap = n * crop - length
    step = crop - (overlap / (n - 1) if overlap > 0 else 0)
    return [int(j * step) for j in range(n)]
