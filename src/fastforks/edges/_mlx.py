"""The edges runners' input and output steps on MLX, NumPy in and out: no PyTorch (`edges._ops` is the torch twin).

- `to_detect`: `[B, 3, H, W]` in `[0, 1]` -> the 8-bit levels (float32 0..255) at the detect size, as OpenCV's
  `INTER_AREA` when shrinking and `INTER_CUBIC` when enlarging (both separable: a weight matrix per axis).
- `safe_step`: controlnet_aux's 3-level quantizer.
- `to_input`: a `[B, h, w]` map -> the input size (bilinear, `INTER_LINEAR`).
"""

from __future__ import annotations

import functools
import math

import numpy as np

from fastforks._core.mlx import mx
from fastforks.edges._runner import detect_size
from fastforks.shared import mlx_matting as mm

__all__ = ["safe_step", "to_detect", "to_input"]

_AREA_EPS = 1e-3  # fixed: OpenCV computeResizeAreaTab's threshold for partial source cells


@functools.lru_cache(maxsize=32)
def _area(n_in: int, n_out: int) -> mx.array:
    """`[n_out, n_in]` weights of OpenCV's INTER_AREA (shrinking) along one axis."""
    scale = n_in / n_out
    out = np.zeros((n_out, n_in), np.float32)
    for o in range(n_out):
        f1 = o * scale
        f2 = f1 + scale
        cell = min(scale, n_in - f1)
        s2 = min(math.floor(f2), n_in - 1)
        s1 = min(math.ceil(f1), s2)
        if s1 - f1 > _AREA_EPS:
            out[o, s1 - 1] += (s1 - f1) / cell
        out[o, s1:s2] += 1.0 / cell
        if f2 - s2 > _AREA_EPS:
            out[o, s2] += min(f2 - s2, 1.0, cell) / cell
    return mx.array(out)


def to_detect(image: mx.array, resolution: int) -> mx.array:
    """`[B, 3, H, W]` in `[0, 1]` -> uint8 levels (0..255, float32) at the detect size (see the module)."""
    h, w = image.shape[2:]
    size = detect_size(h, w, resolution)
    levels = mx.clip(mx.round(image * 255), 0, 255)
    if size == (h, w):
        return levels
    if resolution > min(h, w):
        v = mm.resize_cubic(levels, size)
    else:
        v = mx.matmul(mx.matmul(_area(h, size[0]), levels), _area(w, size[1]).T)
        if h % size[0] == 0 and w % size[1] == 0:  # OpenCV's integer-factor path: ties round up
            return mx.clip(mx.floor(v + 0.5), 0, 255)
    return mx.clip(mx.round(v), 0, 255)


def safe_step(x: mx.array, step: int = 2) -> mx.array:
    """controlnet_aux `safe_step` (`int(x * (step + 1)) / step`, x >= 0) with its 8-bit output's clip to 1."""
    return mx.minimum(mx.floor(x * (step + 1)) / step, 1.0)


def to_input(edges: mx.array, size: tuple[int, int]) -> mx.array:
    """`[B, h, w]` map at the detect size -> `[B, H, W]` at `size` (bilinear)."""
    if tuple(edges.shape[1:]) == tuple(size):
        return edges
    return mm.resize(edges[:, None], size)[:, 0]
