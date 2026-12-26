"""The square face crop of GNM Prediction, as its OpenCV code samples it, on the image's device."""

from __future__ import annotations

import math

import torch

from .params import PADDING, PRESCALE


def regions(boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Centres `[P, 2]` and sizes `[P, 2]` (equal sides) of the crops of `boxes` `[P, 4]`."""
    side = (boxes[:, 2:] - boxes[:, :2]).amax(1, keepdim=True) * PADDING
    return (boxes[:, :2] + boxes[:, 2:]) * 0.5, side.expand(-1, 2)


def _axis(  # noqa: PLR0913 - one axis of a crop
    start: float, side: float, size: int, length: int, device: torch.device, *, replicate: bool
) -> tuple[slice, torch.Tensor]:
    """The source pixels of one crop axis and their weights `[size, pixels]`.

    A crop pixel is a linear mix of two pixels of the image shrunk by area averaging to `PRESCALE` times the crop's
    resolution (or of the image itself where that would enlarge it).
    """
    shrink = min(PRESCALE * size / side, 1.0) if side > 0 else 1.0
    count = max(round(length * shrink), 1)  # pixels of the shrunk image
    x = (torch.arange(size, device=device, dtype=torch.float32) * (side / size) + start) * shrink
    low = min(max(math.floor(start * shrink) - 1, 0), count - 1)
    high = min(max(math.ceil((start + side) * shrink) + 1, low), count - 1)
    window = slice(min(math.floor(low / shrink), length - 1), min(math.ceil((high + 1) / shrink), length))
    pixels = torch.arange(window.start, window.stop, device=device, dtype=torch.float32)
    x0 = x.floor()
    out = pixels.new_zeros(size, pixels.shape[0])
    for cell, weight in ((x0, 1 - (x - x0)), (x0 + 1, x - x0)):
        inside = (cell >= 0) & (cell < count)
        at = cell.clamp(low, high)[:, None] / shrink
        width = (torch.minimum(pixels + 1, at + 1 / shrink) - torch.maximum(pixels, at)).clamp_(min=0)
        width /= width.sum(1, keepdim=True)
        out += width * (weight if replicate else weight * inside)[:, None]
    return window, out


def crop(image: torch.Tensor, centre: torch.Tensor, side: torch.Tensor, size: int, *, replicate: bool) -> torch.Tensor:
    """`[P, 3, size, size]` float32 RGB in 0..1 (rounded to 8 bits, as the networks were trained on).

    Args:
        image: `[1, 3, H, W]` in 0..1.
        centre: `[P, 2]` crop centres in pixels.
        side: `[P, 2]` crop sides in pixels.
        size: Side of the result.
        replicate: Repeat the image's border outside it, else black.
    """
    height, width = image.shape[-2:]
    out = image.new_empty((centre.shape[0], 3, size, size), dtype=torch.float32)
    for i, (cx, cy, s) in enumerate(torch.cat((centre, side[:, :1]), 1).tolist()):
        xs, wx = _axis(cx - s / 2, s, size, width, image.device, replicate=replicate)
        ys, wy = _axis(cy - s / 2, s, size, height, image.device, replicate=replicate)
        torch.matmul(wy, image[0, :, ys, xs].float() @ wx.T, out=out[i])
    return out.mul_(255).round_().div_(255)
