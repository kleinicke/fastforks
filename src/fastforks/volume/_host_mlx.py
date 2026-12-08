"""The sliding window of one `MlxUNet` on NumPy arrays: windows, weighted float16 sums and the argmax on MLX.

`MlxPredictor._accumulate` (`_mlx`) runs this on torch tensors; the torch-free runners (`models/*/mlx.py`) call it
directly.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.volume._host import gaussian
from fastforks.volume._plan import depth_slices, sliding_steps

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.volume._plan import Plan
    from fastforks.volume.mlx_net import MlxUNet

__all__ = ["accumulate"]

# one thread per voxel over its contiguous heads: 120 ms of `mx.argmax` -> 8 ms (112 x 112 x 128, 118 heads, M1 Pro)
_ARGMAX_SOURCE = """
const int C = x_shape[x_ndim - 1];
const device half* p = x + size_t(thread_position_in_grid.x) * C;
half best = p[0];
int label = 0;
int c = 1;
for (; c + 4 <= C; c += 4) {
    const half4 v = half4(*(const device packed_half4*)(p + c));
    if (any(v > best)) {
        for (int k = 0; k < 4; ++k) {
            if (v[k] > best) {
                best = v[k];
                label = c + k;
            }
        }
    }
}
for (; c < C; ++c) {
    if (p[c] > best) {
        best = p[c];
        label = c;
    }
}
out[thread_position_in_grid.x] = ushort(label);
"""


@cache
def _argmax_kernel() -> Any:  # noqa: ANN401 - an `mx.fast` kernel
    return mx.fast.metal_kernel(name="vol_argmax", input_names=["x"], output_names=["out"], source=_ARGMAX_SOURCE)


def _argmax(x: mx.array) -> mx.array:
    """`mx.argmax(x, axis=-1)` (ties: the first) of finite float16 `[..., heads]`, as uint16."""
    shape = x.shape[:-1]
    n = x.size // x.shape[-1]
    return _argmax_kernel()(
        inputs=[x], grid=(n, 1, 1), threadgroup=(256, 1, 1), output_shapes=[shape], output_dtypes=[mx.uint16]
    )[0]


@cache
def _weighted_add() -> Callable[..., Any]:
    """`float16(sums + logits * weights)` in one fused kernel: neither product nor sum is stored on the way."""
    return mx.compile(lambda s, y, g: (s + y * g).astype(mx.float16))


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
                y = net.logits(xm[None, a : a + k0, ys, xs])[0]  # [*patch, heads]
                for physical, local in depth_slices(a, k0, k0):
                    acc[physical, ys, xs] = _weighted_add()(acc[physical, ys, xs], y[local], g[local])
                mx.eval(acc)
                del y
        end = steps[0][i + 1] if i + 1 < len(steps[0]) else d
        for physical, local in depth_slices(a, end - a, k0):
            idx = _argmax(acc[physical]).astype(mx.uint8 if kind is np.uint8 else mx.int16)
            if i + 1 < len(steps[0]):
                acc[physical] = mx.zeros((1,), dtype=mx.float16)
            mx.eval(idx, acc)
            labels[a + local.start : a + local.stop] = np.array(idx)
    return labels
