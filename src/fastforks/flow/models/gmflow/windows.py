"""The token gathers of GMFlow's shifted-window Transformer (NumPy: no PyTorch)."""

from __future__ import annotations

import functools
import itertools

import numpy as np


def bands(size: int, window: int) -> list[tuple[int, int]]:
    """Image rows (or columns) of upstream's shifted-window regions: half a window, whole windows, the rest."""
    shift = window // 2
    edges = [0, *range(shift, size, window), size]
    return [(a, z) for a, z in itertools.pairwise(edges) if z > a]


@functools.lru_cache(maxsize=8)
def window_orders(h: int, w: int, splits: int) -> tuple[tuple[np.ndarray, ...], tuple[tuple[int, int, int], ...]]:
    """Token gathers between image order, the window order of a `splits` x `splits` Swin layer and its region order.

    Upstream's shifted layer rolls by minus half a window, splits into windows and masks the pairs of tokens that the
    roll brought together from opposite image edges (-100 before the softmax). Its attention is that of the regions
    the mask leaves: the image cut half a window off each edge and then every window. The region order lists them by
    size, so each size is one batch of unmasked attention (`groups`: start, regions, tokens per region).

    Returns (image -> windows, windows -> regions, regions -> windows, regions -> image, windows -> image) and `groups`.
    """
    wh, ww = h // splits, w // splits
    image = np.arange(h * w).reshape(h, w)
    plain = image.reshape(splits, wh, splits, ww).transpose(0, 2, 1, 3).reshape(-1)
    by_size: dict[int, list[np.ndarray]] = {}
    for r0, r1 in bands(h, wh):
        for c0, c1 in bands(w, ww):
            by_size.setdefault((r1 - r0) * (c1 - c0), []).append(image[r0:r1, c0:c1].reshape(-1))
    groups, start = [], 0
    for size, regions in sorted(by_size.items(), reverse=True):
        groups.append((start, len(regions), size))
        start += len(regions) * size
    region = np.concatenate([t for _, regions in sorted(by_size.items(), reverse=True) for t in regions])

    def to_image(order: np.ndarray) -> np.ndarray:
        back = np.empty_like(order)
        back[order] = np.arange(order.size)
        return back

    plain_back, region_back = to_image(plain), to_image(region)
    orders = plain, plain_back[region], region_back[plain], region_back, plain_back
    return orders, tuple(groups)
