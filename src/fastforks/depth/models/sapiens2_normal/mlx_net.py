"""Sapiens2 normals on Apple MLX (`fastforks.shared.mlx_sapiens2`): shared backbone and `NormalHead`, channels last.

The head is 3 x 3 convolutions (`mx.conv2d`), InstanceNorm + SiLU (one fused kernel) and four PixelShuffle upsamplings.
The convolutions in front of an InstanceNorm drop their bias (the norm subtracts it again); an upsampling conv keeps
its bias, since the shuffle spreads its channels over different output channels. The upsampling convs' output channels
are stored in (row, column, channel) order; one kernel does the bias, the shuffle, the InstanceNorm and the SiLU.
"""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastforks._core.mlx import metal_kernel, mx
from fastforks.kernels.graph_mlx import ops
from fastforks.shared import mlx_sapiens2 as core
from fastforks.shared.swin_sr import mlx_net as swin

from .params import SHUFFLE

LAYOUT = "sapiens2-normal-v2"
_OHWI_DIMS = 4  # a conv weight `[out, 3, 3, in]` (not unfolded)
IM2COL_PIXELS = 4096  # a 3 x 3 conv whose map has at most this many pixels is one GEMM of the unfolded input
SOURCES = (*core.SOURCES, Path(__file__), Path(__file__).with_name("net.py"))
_R = SHUFFLE


def _conv3(m: Any, dtype: mx.Dtype, *, shuffle: bool = False, unfolded: bool = False) -> mx.array:
    """A 3 x 3 conv weight as `[out, 3, 3, in]` (`shuffle`: output channels (c, i, j) -> (i, j, c)).

    `unfolded`: as `[9 in, out]`, the rows in (row, column, channel) order of `_conv3x3`'s unfolded input.
    """
    o, i = m.weight.shape[:2]

    def make() -> Any:
        w = m.weight.detach().double().numpy()
        if shuffle:
            w = w.reshape(o // _R**2, _R, _R, i, 3, 3).transpose(1, 2, 0, 3, 4, 5).reshape(o, i, 3, 3)
        return w.transpose(2, 3, 1, 0).reshape(9 * i, o) if unfolded else w.transpose(0, 2, 3, 1)

    return swin.derived((9 * i, o) if unfolded else (o, 3, 3, i), dtype, make)


def _conv3x3(x: mx.array, w: mx.array) -> mx.array:
    """3 x 3 conv, zero padding 1, of one map `[H, W, C]` with `_conv3(unfolded=True)` weights -> `[H, W, out]`.

    `mx.conv2d` runs a map of a few thousand pixels at 1.7 TFLOP/s (64 x 48 x 1536 -> 3072: 151 ms); the unfolded input
    (9 x the map, 85 MB there) against the weight is one GEMM at about 4.4 (56 ms), accumulated in float32 once.
    """
    h, wd, c = x.shape
    xp = mx.pad(x, [(1, 1), (1, 1), (0, 0)])
    cols = mx.concatenate([xp[i : i + h, j : j + wd] for i in range(3) for j in range(3)], axis=-1)
    return (cols.reshape(h * wd, 9 * c) @ w).reshape(h, wd, -1)


def _shuffled_bias(m: Any, dtype: mx.Dtype) -> mx.array:
    n = m.bias.shape[0]
    return swin.derived(
        (n,), dtype, lambda: m.bias.detach().double().numpy().reshape(n // _R**2, _R, _R).transpose(1, 2, 0).reshape(n)
    )


_SHUFFLE_NORM_SILU = metal_kernel(
    name="sapiens_normal_shuffle_norm_silu",
    input_names=["x", "bias", "a", "m"],
    output_names=["out"],
    source="""
        // one element of the conv output [H, W, r r C] (channels (row, column, c)): bias, InstanceNorm of its channel c
        // and SiLU in float32, written to its place in the shuffled map [r H, r W, C]
        uint i = thread_position_in_grid.x;
        uint k = i % (R * R * C);
        uint pix = i / (R * R * C);
        uint c = k % C, ij = k / C;
        uint y = (pix / W) * R + ij / R, xx = (pix % W) * R + ij % R;
        float v = (float(x[i]) + bias[k] - m[c]) * a[c];
        out[(y * (W * R) + xx) * C + c] = T(v / (1.0f + exp(-v)));
    """,
)


def shuffle_norm_silu(x: mx.array, bias: mx.array) -> mx.array:
    """`PixelShuffle` + InstanceNorm + SiLU of a conv output `[H, W, r r C]` (without its `bias`) -> `[r H, r W, C]`.

    The shuffled channel c collects the r r conv channels (i, j, c): the statistics of the four add up (equal counts),
    and the bias moves the means only.
    """
    h, w, k = x.shape
    c = k // _R**2
    x = mx.contiguous(x)
    mean, var = ops.channel_stats(x.reshape(-1, k))
    mean = mean + bias.astype(mx.float32)
    second = (var + mx.square(mean)).reshape(_R**2, c).mean(axis=0)
    m = mean.reshape(_R**2, c).mean(axis=0)
    a = mx.rsqrt(second - mx.square(m) + core.IN_EPS)
    return _SHUFFLE_NORM_SILU(
        inputs=[x, bias.astype(mx.float32), a, m], template=[("T", x.dtype), ("C", c), ("W", w), ("R", _R)],
        grid=(x.size, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(h * _R, w * _R, c)], output_dtypes=[x.dtype],
    )[0]  # fmt: skip


def _conv(x: mx.array, w: mx.array) -> mx.array:
    """3 x 3 conv, zero padding 1, of one map `[H, W, C]`: unfolded GEMM weights (2 dims) or `[out, 3, 3, in]`."""
    return mx.conv2d(x[None], w, padding=1)[0] if w.ndim == _OHWI_DIMS else _conv3x3(x, w)


class Head:
    """The `NormalHead` of one loaded network (weights in the run dtype)."""

    def __init__(self, head: Any, dtype: mx.Dtype, grid: tuple[int, int]) -> None:
        """The layers of the torch head (or its meta skeleton on a cache hit); `grid`: the backbone's token grid."""
        small = [grid[0] * grid[1] * 4**k <= IM2COL_PIXELS for k in range(len(head.ups) + 1)]  # map of layer k
        self.input = _conv3(head.input_conv[0], dtype, unfolded=small[0])
        self.ups = [
            (_conv3(m, dtype, shuffle=True, unfolded=small[k]), _shuffled_bias(m, dtype))
            for k, m in enumerate(head.ups)
        ]
        self.convs = [_conv3(m, dtype) for m in head.convs]
        out = head.conv_normal
        self.out = swin.derived(
            (out.in_channels, out.out_channels), dtype, lambda: out.weight.detach().double().numpy()[:, :, 0, 0].T
        )
        self.out_bias = swin.arr(out.bias, dtype)

    def __call__(self, f: mx.array) -> mx.array:
        """One image's feature map `[gh, gw, C]` -> raw normals `[16 gh, 16 gw, 3]` (lazy)."""
        f = core.inorm_silu(_conv(f, self.input))
        mx.eval(f)
        for w, b in self.ups:
            f = shuffle_norm_silu(_conv(f, w), b)
            mx.eval(f)
        for w in self.convs:
            f = core.inorm_silu(mx.conv2d(f[None], w, padding=1)[0])
            mx.eval(f)
        h, w, c = f.shape
        return mx.addmm(self.out_bias, f.reshape(-1, c), self.out).reshape(h, w, 3)


class Network:
    """The Sapiens2 normal network of one loaded model: normalised `[B, 3, H, W]` -> normals `[B, H, W, 3]`."""

    def __init__(self, net: Any, dtype: str, grid: tuple[int, int]) -> None:
        """The arrays of the torch `Sapiens2` (or its meta skeleton on a cache hit)."""
        dt = getattr(mx, dtype)
        self.backbone = core.Backbone(net.backbone, dt, grid)
        self.head = Head(net.decode_head, dt, grid)

    def __call__(self, x: mx.array) -> mx.array:
        """Raw normals in the run dtype (lazy), one image's decoder at a time."""
        f = self.backbone(x)
        return mx.stack([self.head(f[i]) for i in range(f.shape[0])])
