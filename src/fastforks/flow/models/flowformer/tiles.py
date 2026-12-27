"""Overlapping tiles of FlowFormer's training size (NumPy or PyTorch arrays, no PyTorch import).

The position encodings and the latent cost tokens fit the crops of the training only; upstream evaluates in tiles too
(`evaluate_FlowFormer_tile.py`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

TILE = (432, 960)  # fixed: height and width of the training crops
OVERLAP = 64  # fixed: least number of shared pixels of neighbouring tiles


def spans(size: int, tile: int) -> list[slice]:
    """Evenly spaced tiles over `size` pixels, starts on multiples of 8; one span up to 1/8 more than `tile`."""
    if size <= tile + tile // 8:
        return [slice(0, size)]
    n = -((OVERLAP - size) // (tile - OVERLAP))
    starts = [min(round(i * (size - tile) / (n - 1) / 8) * 8, size - tile) for i in range(n)]
    return [slice(s, s + tile) for s in starts]


def _ramp(tile: slice) -> np.ndarray:
    """Weights that fall linearly from the middle of a tile to its borders."""
    x = np.arange(tile.stop - tile.start, dtype=np.float32) + 0.5
    return np.minimum(x, x[::-1]) / len(x)


def tiled(run: Callable[[Any, Any], Any], image1: Any, image2: Any) -> Any:  # noqa: ANN401 - tensors or arrays
    """`run(image1, image2)` of `[B, 3, H, W]` pairs -> the flow `[B, 2, H, W]`, in tiles where the image is larger."""
    h, w = image1.shape[-2:]
    grid = [(y, x) for y in spans(h, TILE[0]) for x in spans(w, TILE[1])]
    if len(grid) == 1:
        return run(image1, image2)
    flow: Any = None
    total = np.zeros((h, w), np.float32)
    for y, x in grid:
        weight = _ramp(y)[:, None] * _ramp(x)[None]
        total[y, x] += weight
        a, b = image1[..., y, x], image2[..., y, x]
        if isinstance(image1, np.ndarray):
            part = run(a, b)
            flow = np.zeros((len(image1), 2, h, w), np.float32) if flow is None else flow
        else:
            part = run(a.contiguous(), b.contiguous())
            flow = part.new_zeros((len(image1), 2, h, w)) if flow is None else flow
            weight = part.new_tensor(weight)
        flow[..., y, x] += part * weight
    return flow / (total if isinstance(flow, np.ndarray) else flow.new_tensor(total))
