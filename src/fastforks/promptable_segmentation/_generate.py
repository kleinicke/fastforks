"""Automatic masks: upstream `SamAutomaticMaskGenerator` / `SAM2AutomaticMaskGenerator` with their defaults, no crops.

A grid of points, three candidate masks per point, kept by predicted IoU and stability, duplicates removed by box NMS.
Upstream keeps every candidate at the size of the image; here the low-resolution logits are kept, and only the masks of
the result are resized to a large image.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["candidates", "distinct", "mask_boxes", "point_grid"]

STABILITY_OFFSET = 1.0  # fixed: upstream `stability_score_offset`, in logits
NMS_IOU = 0.7  # fixed: upstream `box_nms_thresh`
JUDGE_SIZE = 1024  # fixed: longest side at which masks are judged (512 loses 10 % of upstream's masks, more is slower)
JUDGE_BATCH = 32  # fixed: masks resized at once


def point_grid(side: int, size: tuple[int, int], device: torch.device) -> torch.Tensor:
    """`side * side` points `(x, y)` in pixels of an image of `size`, at the centres of equal cells, row by row."""
    at = (torch.arange(side, dtype=torch.float32) + 0.5) / side
    y, x = torch.meshgrid(at * size[0], at * size[1], indexing="ij")
    return torch.stack([x, y], -1).flatten(0, 1).to(device)


def candidates(  # noqa: PLR0913 - the maps, how to resize them, the two thresholds
    logits: torch.Tensor,
    scores: torch.Tensor,
    size: tuple[int, int],
    upsample: Callable[[torch.Tensor, tuple[int, int]], torch.Tensor],
    *,
    min_score: float,
    min_stability: float,
) -> dict[str, torch.Tensor]:
    """The masks `[P, M, h, w]` that pass both filters: `logits [K, h, w]` (float16), `scores`, `stability`, `boxes`.

    Stability and boxes are those of the masks resized to the image `size`, or to `JUDGE_SIZE` for a larger image.
    """
    shrink = min(1.0, JUDGE_SIZE / max(size))
    size = (max(1, round(size[0] * shrink)), max(1, round(size[1] * shrink)))
    sure = (scores.flatten() > min_score).nonzero()[:, 0]
    logits, scores = logits.flatten(0, 1)[sure], scores.flatten()[sure].float()
    stability, boxes = scores.new_zeros(len(scores)), scores.new_zeros(len(scores), 4)
    for i in range(0, len(scores), JUDGE_BATCH):
        part = slice(i, i + JUDGE_BATCH)
        full = upsample(logits[part, None].float(), size)[:, 0]
        inner, outer = ((full > t).sum((1, 2)) for t in (STABILITY_OFFSET, -STABILITY_OFFSET))
        stability[part] = inner / outer.clamp(min=1)
        boxes[part] = mask_boxes(full > 0)
    keep = ((stability >= min_stability) & (stability > 0)).nonzero()[:, 0]
    return {"logits": logits[keep].half(), "scores": scores[keep], "stability": stability[keep], "boxes": boxes[keep]}


def mask_boxes(masks: torch.Tensor) -> torch.Tensor:
    """The boxes `(x0, y0, x1, y1)` around the pixels of `[N, H, W]` bool masks: `[N, 4]` float32 (empty: zeros)."""
    ends = []
    for line in (masks.any(1), masks.any(2)):  # columns, rows
        on = line.int()
        ends.append((on.argmax(1), line.shape[1] - on.flip(1).argmax(1)))
    (x0, x1), (y0, y1) = ends
    return torch.stack([x0, y0, x1, y1], 1) * masks.any(1).any(1, keepdim=True).float()


def distinct(boxes: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Indices that greedy box NMS keeps, best score first. The overlaps are computed on the device."""
    order = scores.argsort(descending=True, stable=True)
    b = boxes[order]
    area = (b[:, 2:] - b[:, :2]).prod(1)
    both = (torch.minimum(b[:, None, 2:], b[:, 2:]) - torch.maximum(b[:, None, :2], b[:, :2])).clamp(min=0).prod(-1)
    over = (both > NMS_IOU * (area[:, None] + area - both)).cpu().numpy()
    keep: list[int] = []
    for i in range(len(over)):
        if not over[i, keep].any():
            keep.append(i)
    return order[torch.tensor(keep, dtype=torch.long, device=order.device)]
