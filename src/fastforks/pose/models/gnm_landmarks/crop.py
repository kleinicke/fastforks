"""The square face crop of GNM Prediction, as its OpenCV code samples it, on the image's device."""

from __future__ import annotations

import math

import torch

from .params import PADDING, PRESCALE

_FACES = 8  # crops whose weights are made at once on a GPU (fewer launches; the widest one sets the memory)


def regions(boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Centres `[P, 2]` and sizes `[P, 2]` (equal sides) of the crops of `boxes` `[P, 4]`."""
    side = (boxes[:, 2:] - boxes[:, :2]).amax(1, keepdim=True) * PADDING
    return (boxes[:, :2] + boxes[:, 2:]) * 0.5, side.expand(-1, 2)


def next_box(points: torch.Tensor, height: int, width: int) -> tuple[float, float, float, float] | None:
    """The box around face points `[N, 2]`; `None` where they show no face in the image (as Google's detector)."""
    points = points[points.isfinite().all(1)]
    if len(points) < 2:  # noqa: PLR2004 - a box takes two points
        return None
    x0, y0, x1, y1 = torch.cat((points.amin(0), points.amax(0))).tolist()
    if x1 - x0 < 1 or y1 - y0 < 1 or x0 >= width or y0 >= height or x1 <= 0 or y1 <= 0:
        return None
    return x0, y0, x1, y1


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over union of two boxes."""
    shared = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def _axes(  # noqa: PLR0913 - the axes of some crops
    starts: list[float], sides: list[float], size: int, lengths: list[int], device: torch.device, *, replicate: bool
) -> tuple[list[slice], torch.Tensor]:
    """The source pixels of crop axes and their weights `[axes, size, most pixels]`.

    A crop pixel is a linear mix of two pixels of the image shrunk by area averaging to `PRESCALE` times the crop's
    resolution (or of the image itself where that would enlarge it).
    """
    rows, windows = [], []
    for start, side, length in zip(starts, sides, lengths, strict=True):
        shrink = min(PRESCALE * size / side, 1.0) if side > 0 else 1.0
        count = max(round(length * shrink), 1)  # pixels of the shrunk image
        low = min(max(math.floor(start * shrink) - 1, 0), count - 1)
        high = min(max(math.ceil((start + side) * shrink) + 1, low), count - 1)
        windows.append(slice(min(math.floor(low / shrink), length - 1), min(math.ceil((high + 1) / shrink), length)))
        rows.append((start * shrink, side * shrink / size, 1 / shrink, count, low, high, *_ends(windows[-1])))
    first, step, cell, count, low, high, begin, end = torch.tensor(rows, device=device).T[..., None, None]
    x = torch.arange(size, device=device)[:, None] * step + first
    taps = torch.arange(math.ceil(max(row[2] for row in rows)) + 1, device=device)  # source pixels under one shrunk one
    x0 = x.floor()
    out = x.new_zeros(len(rows), size, max(w.stop - w.start for w in windows))
    for at, weight in ((x0, 1 - (x - x0)), (x0 + 1, x - x0)):
        left = at.clamp(low, high) * cell
        pixels = left.floor() + taps
        width = (torch.minimum(pixels + 1, left + cell) - torch.maximum(pixels, left)).clamp_(min=0) * (pixels < end)
        width /= width.sum(-1, keepdim=True)
        width *= weight if replicate else weight * ((at >= 0) & (at < count))
        out.scatter_add_(-1, (pixels - begin).long().clamp_(0, out.shape[-1] - 1), width)
    return windows, out


def _ends(window: slice) -> tuple[int, int]:
    return window.start, window.stop


def crop(image: torch.Tensor, centre: torch.Tensor, side: torch.Tensor, size: int, *, replicate: bool) -> torch.Tensor:
    """`[P, 3, size, size]` float32 RGB in 0..1 (rounded to 8 bits, as the networks were trained on).

    Args:
        image: `[1, 3, H, W]`, uint8 or float in 0..1.
        centre: `[P, 2]` crop centres in pixels.
        side: `[P, 2]` crop sides in pixels.
        size: Side of the result.
        replicate: Repeat the image's border outside it, else black.
    """
    height, width = image.shape[-2:]
    out = image.new_empty((centre.shape[0], 3, size, size), dtype=torch.float32)
    faces = torch.cat((centre, side[:, :1]), 1).tolist()
    group = _FACES if image.is_cuda else 1
    for i in range(0, len(faces), group):
        cx, cy, sides = zip(*faces[i : i + group], strict=True)
        n = len(sides)
        starts = [c - s / 2 for c, s in zip(cx + cy, sides * 2, strict=True)]
        windows, weights = _axes(
            starts, [*sides, *sides], size, [width] * n + [height] * n, image.device, replicate=replicate
        )
        for j, (xs, ys, wx, wy) in enumerate(zip(windows[:n], windows[n:], *weights.split(n), strict=True), i):
            part = image[0, :, ys, xs].float()
            torch.matmul(wy[:, : part.shape[1]], part @ wx[:, : part.shape[2]].T, out=out[j])
    if image.dtype != torch.uint8:
        out.mul_(255)
    return out.round_().div_(255)
