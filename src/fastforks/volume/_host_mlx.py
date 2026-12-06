"""The sliding window of one `MlxUNet` on NumPy arrays: windows, weighted float16 sums and the argmax on MLX.

`MlxPredictor._accumulate` (`_mlx`) runs this on torch tensors; the torch-free runners (`models/*/mlx.py`) call it
directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx
from fastforks.volume._host import gaussian
from fastforks.volume._plan import depth_slices, sliding_steps

if TYPE_CHECKING:
    from fastforks.volume._plan import Plan
    from fastforks.volume.mlx_net import MlxUNet

__all__ = ["accumulate"]


def accumulate(net: MlxUNet, plan: Plan, step: float, x: np.ndarray) -> np.ndarray:
    """Labels `[D, H, W]` (uint8, int16 above 255) of the padded float32 data `x` `[C, D, H, W]`, argmax labels.

    The rounding is nnU-Net's: each window's logits (run dtype) times the float16 Gaussian, added to the float16 sums
    and rounded. The sums are `[patch depth, H, W, heads]`, so a window's logits are added without a transpose and the
    argmax reads the heads contiguously; one window per network call (two only raise the peak). Planes are decided and
    their sums cleared as soon as no later window touches them.
    """
    k0, k1, k2 = plan.patch_size
    g = mx.array(gaussian(plan.patch_size))[..., None]
    steps = sliding_steps(x.shape[1:], plan.patch_size, step)
    d, h, w = x.shape[1:]
    kind = np.uint8 if plan.n_labels <= 256 else np.int16  # noqa: PLR2004 - `_nnunet._labels_dtype`
    xm = mx.contiguous(mx.array(x).transpose(1, 2, 3, 0).astype(net.dtype))  # [D, H, W, C]
    acc = mx.zeros((k0, h, w, plan.n_outputs), dtype=mx.float16)
    labels = np.empty((d, h, w), dtype=kind)
    for i, a in enumerate(steps[0]):
        for b in steps[1]:
            for c in steps[2]:
                ys, xs = slice(b, b + k1), slice(c, c + k2)
                y = net.logits(xm[None, a : a + k0, ys, xs])[0] * g  # [*patch, heads]
                for physical, local in depth_slices(a, k0, k0):
                    acc[physical, ys, xs] = (acc[physical, ys, xs] + y[local]).astype(mx.float16)
                mx.eval(acc)
                del y
        end = steps[0][i + 1] if i + 1 < len(steps[0]) else d
        for physical, local in depth_slices(a, end - a, k0):
            idx = mx.argmax(acc[physical], axis=-1).astype(mx.uint8 if kind is np.uint8 else mx.int16)
            if i + 1 < len(steps[0]):
                acc[physical] = mx.zeros((1,), dtype=mx.float16)
            mx.eval(idx, acc)
            labels[a + local.start : a + local.stop] = np.array(idx)
    return labels
