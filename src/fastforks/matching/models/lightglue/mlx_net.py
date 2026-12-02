"""DISK's U-Net on Apple MLX, written in `mlx.core` operations: `MlxDisk(sd, dtype).maps(x)`, `.describe(...)`.

`net.disk.Unet` (5 x 5 convs, 5 down blocks with 2 x 2 average pools, 4 up blocks with bilinear x2 upsampling and the
skip concatenated, an instance norm and a per-channel PReLU before every conv but the first) built from the
extractor's state dict, with the last conv split in two: the 128 descriptor channels (the run dtype) and the one heatmap
channel (float32). That conv is four fifths of the U-Net's arithmetic, so the descriptor half runs at the keypoints only
(`describe`): the keypoints come from the heatmap, and 2048 patches are 0.3 % of the dense map's pixels.

float32 in a float16 load: everything up to the last conv's input. A float16 U-Net moves 0.8 % of the heatmap's maxima
(recall 0.9917 on the golden pair), float16-rounded weights alone 0.07 %. The weights are ~4 MB, so the body costs
nothing resident; only the descriptor conv's weights are in the run dtype.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import metal_kernel, mx, tuning
from fastforks.shared import mlx_flow as mf

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["LAYOUT", "PAD", "SOURCES", "MlxDisk"]

LAYOUT = "lightglue-disk-mlx-1"
SOURCES = (Path(__file__), Path(mf.__file__))
PAD = 16  # the U-Net's stride: 4 poolings
_EPS = 1e-5  # `nn.InstanceNorm2d`'s default


STATS_MB = 64  # float32 rows per partial sum of the statistics (a whole-map `mx.var` holds float32 copies of the map)


@functools.partial(mx.compile, shapeless=True)
def _affine_gate(x: mx.array, scale: mx.array, shift: mx.array, slope: mx.array) -> mx.array:
    """The normalisation (one multiply-add) and the PReLU as one fused pass."""
    y = x * scale + shift
    return mx.where(y >= 0, y, y * slope)


def _norm_gate(x: mx.array, slope: mx.array) -> mx.array:
    """Instance norm (no affine, float32 statistics over row blocks) then the per-channel PReLU of an NHWC map."""
    c = x.shape[-1]
    flat = x.reshape(-1, c)
    rows = flat.shape[0]
    step = max(1, (STATS_MB << 20) // (4 * c))
    blocks = [flat[i : i + step] for i in range(0, rows, step)]
    mean = sum(mx.sum(f, axis=0) for f in blocks) / rows
    parts = []
    for f in blocks:
        parts.append(mx.sum(mx.square(f - mean), axis=0))
        if len(blocks) > 1:
            mx.eval(parts[-1])  # one block's float32 copy at a time (queued together they all coexist)
    var = sum(parts) / rows
    scale = mx.rsqrt(var + _EPS)
    return _affine_gate(x, scale, -mean * scale, slope)


def _pool(x: mx.array) -> mx.array:
    """`F.avg_pool2d(x, 2)`."""
    n, h, w, c = x.shape
    return x.reshape(n, h // 2, 2, w // 2, 2, c).mean((2, 4))


# one thread per output value of `[N, 2 H, 2 W, Cu + Cs]`: the first `Cu` channels the bilinear x2 of `x` (taps 3/4 and
# 1/4, the edge repeated: `F.interpolate(scale_factor=2, mode="bilinear", align_corners=False)`), the others `skip`.
# Plain operations (gathers, a blend, the concatenation) held seven copies of the map: 1.6 GB at the 768 x 1024 level.
_UP_CAT = metal_kernel(
    name="disk_up2_cat",
    input_names=["x", "skip"],
    output_names=["out"],
    source="""
        uint H = x_shape[1], W = x_shape[2], Cu = x_shape[3], Cs = skip_shape[3];
        uint OH = 2 * H, OW = 2 * W, C = Cu + Cs;
        uint pix = thread_position_in_grid.x;
        if (pix >= x_shape[0] * OH * OW * C) return;
        uint c = pix % C, t = pix / C;
        uint ox = t % OW, oy = (t / OW) % OH, n = t / (OW * OH);
        if (c >= Cu) {
            out[pix] = skip[t * Cs + (c - Cu)];
            return;
        }
        uint ny = oy / 2, nx = ox / 2;
        uint fy = (oy & 1) ? min(ny + 1, H - 1) : (ny > 0 ? ny - 1 : 0);
        uint fx = (ox & 1) ? min(nx + 1, W - 1) : (nx > 0 ? nx - 1 : 0);
        const device float* src = x + size_t(n) * H * W * Cu + c;
        float near = 0.75f * src[(ny * W + nx) * Cu] + 0.25f * src[(ny * W + fx) * Cu];
        float far = 0.75f * src[(fy * W + nx) * Cu] + 0.25f * src[(fy * W + fx) * Cu];
        out[pix] = 0.75f * near + 0.25f * far;
    """,
)


def _up2_cat(x: mx.array, skip: mx.array) -> mx.array:
    """The bilinear x2 of the NHWC map `x`, the NHWC map `skip` (twice its size) appended on the channels."""
    n, h, w, cu = x.shape
    total = n * 4 * h * w * (cu + skip.shape[3])
    tg = tuning().threadgroup
    return _UP_CAT(
        inputs=[x, skip],
        grid=(-(-total // tg) * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n, 2 * h, 2 * w, cu + skip.shape[3])],
        output_dtypes=[mx.float32],
    )[0]


class MlxDisk:
    """The U-Net: float32 NHWC image `[1, H, W, 3]` (sides multiples of 16) -> heatmap `[1, H, W, 1]`, descriptors."""

    def __init__(self, sd: Mapping[str, Any], dtype: mx.Dtype) -> None:
        """Convert the extractor's state dict `sd` (`unet.path_down.i.1.*`, `unet.path_up.i.conv.*`)."""
        f32 = mx.float32
        n_down = n_up = 0
        while f"unet.path_down.{n_down}.1.3.weight" in sd:
            n_down += 1
        while f"unet.path_up.{n_up}.conv.3.weight" in sd:
            n_up += 1

        def gate(key: str) -> mx.array:
            return mf.put((int(sd[key].shape[0]),), f32, lambda: mf.np64(sd[key]))

        self.down = [mf.conv(sd, f"unet.path_down.{i}.1.3", f32) for i in range(n_down)]
        self.down_gate = [None] + [gate(f"unet.path_down.{i}.1.1.weight") for i in range(1, n_down)]
        self.up = [mf.conv(sd, f"unet.path_up.{i}.conv.3", f32) for i in range(n_up - 1)]
        self.up_gate = [gate(f"unet.path_up.{i}.conv.1.weight") for i in range(n_up)]
        last = f"unet.path_up.{n_up - 1}.conv.3"
        n = int(sd[f"{last}.weight"].shape[0]) - 1  # descriptor channels; the heatmap is the last output
        self.desc = mf.conv(sd, last, dtype, rows=list(range(n)))
        self.heat = mf.conv(sd, last, f32, rows=[n])
        self.dtype = dtype

    def maps(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """`(heatmap [1, H, W, 1] float32, last feature map [1, H, W, C] float32)` of the NHWC image `x`."""
        feats = [x]
        for conv, slope in zip(self.down, self.down_gate, strict=True):
            h = feats[-1]
            feats.append(conv(h if slope is None else _norm_gate(_pool(h), slope)))
        bottom = feats.pop()
        for conv, slope in zip(self.up, self.up_gate, strict=False):
            bottom = conv(_norm_gate(_up2_cat(bottom, feats.pop()), slope))  # each skip is dropped once it is used
        last = _norm_gate(_up2_cat(bottom, feats.pop()), self.up_gate[-1])
        del bottom, feats  # only the last conv's input stays: the two heads read it
        heat = self.heat(last)
        mx.eval(heat)  # its conv's scratch (0.3 GB at 768 x 1024) is gone before anything else is made
        return heat, last

    def describe(self, last: mx.array, ys: np.ndarray, xs: np.ndarray) -> mx.array:
        """The descriptor conv at the pixels `(ys, xs)` only: `[N, 128]` in the run dtype.

        The keypoints are known from the heatmap before the descriptors are needed, so the dense map (four fifths of the
        U-Net's arithmetic, 400 MB at 768 x 1024 in float32) is never made: each descriptor is the 5 x 5 conv's output
        at one pixel, a GEMM over its zero-padded patch of `last`.
        """
        _, h, w, c = last.shape
        k = int(self.desc.w.shape[1])
        if not len(ys):
            return mx.zeros((0, self.desc.out), self.dtype)
        taps = np.arange(k) - k // 2
        iy, ix = ys[:, None] + taps, xs[:, None] + taps  # [N, k]
        ok = mx.array(((iy >= 0) & (iy < h))[:, :, None] & ((ix >= 0) & (ix < w))[:, None, :])
        rows, cols = mx.array(iy.clip(0, h - 1))[:, :, None], mx.array(ix.clip(0, w - 1))[:, None, :]
        patch = last[0][rows, cols]  # [N, k, k, C]
        patch = (patch * ok[..., None]).astype(self.dtype).reshape(len(ys), k * k * c)
        return mx.addmm(self.desc.b, patch, self.desc.w.reshape(self.desc.out, -1).T)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """`(heatmap, dense descriptors [1, H, W, 128] in the run dtype)`: the whole map, for the parity tests."""
        heat, last = self.maps(x)
        return heat, self.desc(last.astype(self.dtype))
