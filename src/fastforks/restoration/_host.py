"""The family paddings of the restoration runners on NumPy arrays (no PyTorch), as their PyTorch `pad` methods."""

from __future__ import annotations

import numpy as np

from fastforks.restoration._runner import Crop

__all__ = ["mirror_to_window", "reflect_to_multiple"]


def reflect_to_multiple(x: np.ndarray, k: int) -> tuple[np.ndarray, Crop]:
    """Reflect-pad a `[B, C, H, W]` batch at the bottom / right to a multiple of `k`."""
    h, w = x.shape[-2:]
    if h % k or w % k:
        x = np.pad(x, ((0, 0), (0, 0), (0, -h % k), (0, -w % k)), mode="reflect")
    return x, Crop(0, 0, h, w)


def mirror_to_window(x: np.ndarray, win: int) -> tuple[np.ndarray, Crop]:
    """Mirror-pad at the bottom / right to `(size // win + 1) * win` (`main_test_swinir.py`)."""
    h, w = x.shape[-2:]
    x = np.concatenate([x, x[:, :, ::-1]], 2)[:, :, : (h // win + 1) * win]
    x = np.concatenate([x, x[:, :, :, ::-1]], 3)[:, :, :, : (w // win + 1) * win]
    return x, Crop(0, 0, h, w)
