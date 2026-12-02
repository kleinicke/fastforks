"""MoGe's trunk on Apple MLX (`device="mlx"`): DINOv2 encoder, neck, heads and the metric-scale MLP, hand-written.

As `mx` operations in channels-last layout, from the arrays of the conversion cache (`mlx_convert`, torch-free to
read): nothing is traced, so a first call is the Metal kernels' build and no `torch.export`. The pieces:

- the encoder: the shared DINOv2 blocks (`fastforks.shared.mlx_vit`), the tokens of the read-out blocks projected and
  summed by one matmul each;
- the view-plane uv inputs of the neck: a 1x1 convolution of a map that is linear in the column and in the row, so
  one outer sum of the two axes (no uv map, no convolution);
- transposed convolutions (kernel = stride = 2) as one matmul and a depth-to-space;
- the heads' full-resolution level folded to half resolution (`model._FoldedTop`'s weights), in float32; the neck's
  part of it is one convolution for all heads.

Weights and activations are in the run dtype; the image resize and normalisation, the folded top level and the scale
MLP are float32 (the torch fp16 runner keeps its output convolutions and the scale MLP in float32 too).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks._core.preprocess import IMAGENET_MEAN, IMAGENET_STD
from fastforks.shared.mlx_resize import antialias_weights
from fastforks.shared.mlx_vit import PATCH, dinov2_layers, dinov2_table

__all__ = ["Trunk"]

LAYOUT = "moge-v1"  # the conversion cache layout: change it with `mlx_convert`
SIZES = 4  # input sizes whose position table and resize matrices are kept (least recently used dropped)
_LEVELS = 4  # levels below the folded full-resolution one


def fp32(name: str) -> bool:
    """Arrays stored float32 whatever the run dtype is: the folded tops, the refiner, the position tables."""
    return name.startswith(("f.", "r.", "p.pos.", "p.patch.bias"))


def _pad(x: mx.array) -> mx.array:
    """Replicate padding by one of `[B, H, W, C]`."""
    x = mx.concatenate([x[:, :1], x, x[:, -1:]], axis=1)
    return mx.concatenate([x[:, :, :1], x, x[:, :, -1:]], axis=2)


def _conv(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """3x3 replicate-padded convolution."""
    return mx.conv2d(_pad(x), p[k + ".weight"]) + p[k + ".bias"]


def _res(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """The residual blocks `k.<j>` of one level: `x + conv2(relu(conv1(relu(x))))` each."""
    j = 0
    while f"{k}.{j}.conv1.weight" in p:
        y = _conv(p, f"{k}.{j}.conv1", mx.maximum(x, 0))
        x = x + _conv(p, f"{k}.{j}.conv2", mx.maximum(y, 0))
        j += 1
    return x


def _up(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """Resampler: transposed convolution (kernel = stride = 2: a matmul to the four phases), 3x3 convolution."""
    b, h, w, _ = x.shape
    y = mx.addmm(p[k + ".t.bias"], x, p[k + ".t.weight"])
    y = y.reshape(b, h, w, 2, 2, -1).transpose(0, 1, 3, 2, 4, 5).reshape(b, 2 * h, 2 * w, -1)
    return _conv(p, k + ".conv", y)


def _plane(w: mx.array, bias: mx.array, u: mx.array, v: mx.array) -> mx.array:
    """The 1x1 convolution `w` (`[2, C]`) of the view-plane uv map with axes `u` `[W]`, `v` `[H]`: `[H, W, C]`."""
    return u[None, :, None] * w[0] + (v[:, None, None] * w[1] + bias)


def forward(  # noqa: PLR0913, PLR0917 - the network's pieces
    p: dict[str, mx.array],
    f: dict[str, mx.array],
    heads: int,
    layers: tuple[int, ...],
    names: tuple[str, ...],
    x: mx.array,
    table: mx.array,
    axes: list[tuple[mx.array, mx.array]],
) -> tuple[list[mx.array], mx.array, mx.array]:
    """Normalised `[B, 3, 14 rows, 14 cols]` -> the heads' maps, the scale and the encoder features.

    Args:
        p: Run-dtype parameters of `prepare`.
        f: Its float32 parameters.
        heads: Attention heads of the ViT.
        layers: The ViT blocks read out (1-based).
        names: The heads to run (`"points"`, `"mask"`, `"normal"`).
        x: The resized, normalised image.
        table: `dinov2_table` of the token grid, in the run dtype.
        axes: The view-plane axes `(u, v)` of the five levels: four in the run dtype, the full-resolution one float32.

    Returns:
        Float32 `[B, 16 rows, 16 cols, C]` per head, the metric scale `[B]` and the features `[B, rows, cols, width]`
        (run dtype) the MoGe-3 refiner reads.
    """
    b, rows, cols = x.shape[0], x.shape[2] // PATCH, x.shape[3] // PATCH
    tokens = dinov2_layers(p, heads, x, table, layers)
    feat = tokens[0][:, 1:] @ p["proj0.weight"]
    for i, t in enumerate(tokens[1:], 1):
        feat = feat + t[:, 1:] @ p[f"proj{i}.weight"]
    feat = (feat + p["proj.bias"]).reshape(b, rows, cols, -1)
    cls = tokens[-1][:, 0].astype(mx.float32)
    mx.async_eval(feat, cls)

    levels = []
    y = feat @ p["neck.feat.weight"]
    for i in range(_LEVELS):
        y = _res(p, f"neck.res{i}", y + _plane(p[f"neck.uv{i}.weight"], p[f"neck.uv{i}.bias"], *axes[i]))
        levels.append(y)
        if i < _LEVELS - 1:
            y = _up(p, f"neck.up{i}", y)
    low = mx.conv2d(_pad(levels[-1].astype(mx.float32)), f["top.neck.weight"])
    mx.async_eval(*levels, low)

    outs = []
    at = 0
    for k in names:
        y = _res(p, f"{k}.res0", mx.addmm(p[f"{k}.in0.bias"], levels[0], p[f"{k}.in0.weight"]))
        for i in range(1, _LEVELS):
            y = _up(p, f"{k}.up{i - 1}", y) + mx.addmm(p[f"{k}.in{i}.bias"], levels[i], p[f"{k}.in{i}.weight"])
            y = _res(p, f"{k}.res{i}", y)
        w = f[f"{k}.top.weight"]
        y = mx.conv2d(_pad(y.astype(mx.float32)), w) + low[..., at : at + w.shape[0]]
        at += w.shape[0]
        _, h, wd, c = y.shape
        y = y.reshape(b, h, wd, c // 4, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(b, 2 * h, 2 * wd, c // 4)
        y = y + _plane(f[f"{k}.plane"], f[f"{k}.bias"], *axes[_LEVELS])
        mx.async_eval(y)
        outs.append(y)

    s = cls
    n = sum(k.startswith("scale") for k in f) // 2
    for i in range(n):
        s = mx.addmm(f[f"scale{i}.bias"], s, f[f"scale{i}.weight"])
        s = mx.maximum(s, 0) if i < n - 1 else s
    return outs, mx.exp(s[:, 0]), feat


class Trunk:
    """The MLX trunk of one loaded model: the cached arrays and the per-size tables."""

    def __init__(self, arrays: dict[str, mx.array], config: dict[str, Any], dtype: str, *, normals: bool) -> None:
        """Read `mlx_convert.prepare`'s arrays (the run dtype's, the position tables float32) and configuration."""
        self.dtype = getattr(mx, dtype)
        self.heads = int(config["heads"])
        self.layers = tuple(config["layers"])
        self.names = tuple(n for n in config["names"] if normals or n != "normal")
        p = {
            k[2:]: v
            for k, v in arrays.items()
            if k.startswith("p.") and not (not normals and k.startswith("p.normal."))
        }
        self.f = {
            k[2:]: v for k, v in arrays.items() if k.startswith("f.") and (normals or not k.startswith("f.normal."))
        }
        width = sum(self.f[f"{k}.top.weight"].shape[0] for k in self.names)
        self.f["top.neck.weight"] = self.f["top.neck.weight"][:width]  # the heads that run, in order
        self.pos, self.cls, self.bias = (np.array(p.pop(k)) for k in ("pos.grid", "pos.cls", "patch.bias"))
        self.p = p
        mx.eval(self.p, self.f)
        self.mean = mx.array(np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1))
        self.std = mx.array(np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1))
        self.sizes: OrderedDict[tuple[int, int, int, int], tuple[mx.array, mx.array, mx.array]] = OrderedDict()

    def _tables(self, h: int, w: int, rows: int, cols: int) -> tuple[mx.array, mx.array, mx.array]:
        """Of one input size: the antialiased resize's row and column matrices (float32) and the position table."""
        key = (h, w, rows, cols)
        if key not in self.sizes:
            table = mx.array(dinov2_table(self.cls, self.pos, self.bias, rows, cols)).astype(self.dtype)
            wy = mx.array(antialias_weights(h, rows * PATCH, "bilinear"))  # `[m, n]`: PyTorch's own weights
            wx = mx.array(antialias_weights(w, cols * PATCH, "bilinear")).T
            self.sizes[key] = (wy, wx, table)
            mx.eval(self.sizes[key])
            while len(self.sizes) > SIZES:
                self.sizes.popitem(last=False)
        self.sizes.move_to_end(key)
        return self.sizes[key]

    def __call__(
        self, image: np.ndarray, rows: int, cols: int, axes: list[tuple[np.ndarray, np.ndarray]]
    ) -> tuple[list[mx.array], mx.array, mx.array]:
        """`[B, 3, H, W]` float32 in `[0, 1]` -> `forward`'s lazy outputs; `axes`: the view-plane axes of the levels."""
        wy, wx, table = self._tables(image.shape[2], image.shape[3], rows, cols)
        x = (wy @ mx.array(np.ascontiguousarray(image, np.float32)) @ wx - self.mean) / self.std
        ax = [
            (mx.array(u).astype(dt), mx.array(v).astype(dt))
            for (u, v), dt in zip(axes, [self.dtype] * _LEVELS + [mx.float32], strict=True)
        ]
        return forward(self.p, self.f, self.heads, self.layers, self.names, x, table, ax)
