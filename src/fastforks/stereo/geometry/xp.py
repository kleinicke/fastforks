"""The array functions the camera math uses, from torch for tensors and from NumPy for arrays (torch's names).

One implementation of every camera model then computes both: torch results as before, and NumPy results without
importing torch (the array-only MLX stereo path). `+ - * /`, `sqrt` and `norm3` give the same bits in both; float64
`hypot`, `atan2`, `sin` and `cos` (and float32 `atan2`, `sin`, `cos`) differ by about 1 ulp, which only fisheye and
panorama models and iterative undistortion use.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import arrays
from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    import contextlib

    import torch
else:
    torch = lazy("torch")

__all__ = ["ops", "quiet"]

_SPLIT = 134217729.0  # 2^27 + 1: Veltkamp's split of a float64 into two 26-bit halves


def _fma(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Float64 `a * b + c` rounded once (error-free product and sum), as a fused multiply-add computes it."""
    p = a * b
    t = _SPLIT * a
    ah = t - (t - a)
    t = _SPLIT * b
    bh = t - (t - b)
    al, bl = a - ah, b - bh
    pe = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    s = p + c
    v = s - p
    se = (p - (s - v)) + (c - v)
    r = s + (se + pe)
    return np.where(np.isfinite(r), r, s)


class _NumPy:
    where = staticmethod(np.where)
    isfinite = staticmethod(np.isfinite)
    hypot = staticmethod(np.hypot)
    atan2 = staticmethod(np.arctan2)
    sqrt = staticmethod(np.sqrt)
    sin = staticmethod(np.sin)
    cos = staticmethod(np.cos)
    ones_like = staticmethod(np.ones_like)
    zeros_like = staticmethod(np.zeros_like)
    full_like = staticmethod(np.full_like)
    as_tensor = staticmethod(np.asarray)
    clone = staticmethod(np.copy)

    @staticmethod
    def stack(parts: list, dim: int = 0) -> np.ndarray:
        return np.stack(parts, axis=dim)

    @staticmethod
    def clamp(x: np.ndarray, min: float | None = None, max: float | None = None) -> np.ndarray:  # noqa: A002
        return np.clip(x, min, max)

    @staticmethod
    def norm3(v: np.ndarray) -> np.ndarray:
        """`[..., 1]` length of float64 `[..., 3]` vectors, rounded as `torch.linalg.vector_norm` (a fused last add)."""
        x, y, z = v[..., 0], v[..., 1], v[..., 2]
        return np.sqrt(_fma(z, z, x * x + y * y))[..., None]


class _Torch:
    """Torch itself plus `norm3`."""

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - a torch function
        return getattr(torch, name)

    @staticmethod
    def norm3(v: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(v, dim=-1, keepdim=True)


_TORCH: Any = _Torch()
_NUMPY: Any = _NumPy()


def ops(x: object) -> Any:  # noqa: ANN401 - the namespace of `x`'s kind
    """The functions for `x`: torch's for a tensor, NumPy's (under torch's names) for anything else."""
    return _TORCH if arrays.is_tensor(x) else _NUMPY


def quiet() -> contextlib.AbstractContextManager:
    """Silence NumPy's warnings about invalid pixels (they become NaN and `valid=False`, as in torch)."""
    return np.errstate(all="ignore")
