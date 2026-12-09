"""Prompt Depth Anything on Apple MLX, channels-last.

The Depth Anything V2 ViT and DPT head (`fastforks.shared.depth_anything_v2`) plus the prompt branches.

The maths of `net.PromptDepthAnything` for a resized, normalised `[B, 3, h, w]` image (both sides multiples of 14) and
the prompt scaled to `[0, 1]` (`[B, h', w', 1]`): the sigmoid output `[B, h, w]` (float32).

Every refinement block adds `depth(prompt)` after its second residual unit, with the prompt bilinearly resized
(`align_corners=False`) to that block's resolution. Weights are converted as the Depth Anything V2 port does
(`mlx_net.prepare`: LayerScale folded, projections as matmuls, convolutions as `[O, kH, kW, I]`), plus the four
three-convolution prompt branches. The 1-channel output convolution runs in fp32 (as the torch fp16 runner).
"""

from __future__ import annotations

import functools
import math
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx, sized_compile, tuning
from fastforks._core.np_checkpoint import f64
from fastforks.shared.depth_anything_v2 import mlx_net as dav2
from fastforks.shared.depth_anything_v2.mlx_net import HOST, PATCH, head_params, levels
from fastforks.shared.mlx_port import tap
from fastforks.shared.mlx_vit import dinov2_layers, dinov2_params, dinov2_table

if TYPE_CHECKING:
    from collections.abc import Callable


LAYOUT = "pda-v1"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
HEADS = {"vits": 6, "vitl": 16}
LAYERS = {"vits": (3, 6, 9, 12), "vitl": (5, 12, 18, 24)}  # 1-based blocks of upstream's layer_idxs (2, 5, 8, 11) ...
TABLES = 8  # position tables kept (one per grid size, least recently used dropped)
AREA_EPS = 1e-3  # OpenCV computeResizeAreaTab's threshold for partial source cells


def prepare(state: dict[str, Any]) -> dict[str, mx.array]:
    """Checkpoint tensors (upstream `PromptDA` names) -> the float32 arrays `forward` uses."""
    vit = {k.removeprefix("pretrained."): state.pop(k) for k in list(state) if k.startswith("pretrained.")}
    out = dinov2_params(vit, PATCH)
    for i in range(4):  # the prompt branches: conv(1 -> F), conv(F -> F), conv(F -> F), all 3 x 3
        for j, c in enumerate((0, 2, 4)):
            for t in ("weight", "bias"):
                v = f64(state.pop(f"depth_head.scratch.refinenet{i + 1}.resConfUnit_depth.{c}.{t}"))
                v = v.transpose(0, 2, 3, 1) if t == "weight" else v
                out[f"head.fuse{i}.depth{j}.{t}"] = mx.array(np.ascontiguousarray(v, dtype=np.float32))
    out.update(head_params(state))
    return out


@functools.lru_cache(maxsize=64)
def _bilinear_taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear (`align_corners=False`) taps of one axis: `(i0, i1, weight of i1)`, as torch computes them (fp32)."""
    scale = np.float32(n_in) / np.float32(n_out)
    src = np.maximum((np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * scale - np.float32(0.5), np.float32(0))
    i0 = np.minimum(np.floor(src).astype(np.int32), n_in - 1)
    return i0, np.minimum(i0 + 1, n_in - 1), (src - i0).astype(np.float32)


def _taps(n_in: int, n_out: int, *, aligned: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear taps of one axis (`align_corners` as given), `(i0, i1, weight of i1)`."""
    if not aligned:
        return _bilinear_taps(n_in, n_out)
    src = np.arange(n_out, dtype=np.float32) * (np.float32(n_in - 1) / np.float32(max(n_out - 1, 1)))
    i0 = np.minimum(np.floor(src).astype(np.int32), n_in - 1)
    return i0, np.minimum(i0 + 1, n_in - 1), (src - i0).astype(np.float32)


@functools.lru_cache(maxsize=64)
def _matrix(n_in: int, n_out: int, *, aligned: bool) -> np.ndarray:
    """Dense linear-interpolation matrix `[n_out, n_in]` (float32) of one axis."""
    i0, i1, t = _taps(n_in, n_out, aligned=aligned)
    m = np.zeros((n_out, n_in), np.float32)
    rows = np.arange(n_out)
    np.add.at(m, (rows, i0), 1 - t)
    np.add.at(m, (rows, i1), t)
    return m


def _lerp(x: mx.array, h: int, w: int, *, aligned: bool) -> mx.array:
    """Separable bilinear resize of `[B, H, W, C]`: the width by gathers (on the small rows), the height as a matmul."""
    b, h0, w0, c = x.shape
    if w != w0:
        i0, i1, t = _taps(w0, w, aligned=aligned)
        a = mx.take(x, mx.array(i0), axis=2)
        x = a + (mx.take(x, mx.array(i1), axis=2) - a) * mx.array(t.reshape(1, 1, w, 1)).astype(x.dtype)
    if h != h0:
        x = (mx.array(_matrix(h0, h, aligned=aligned)).astype(x.dtype) @ x.reshape(b, h0, w * c)).reshape(b, h, w, c)
    return x


def bilinear(x: mx.array, h: int, w: int) -> mx.array:
    """`F.interpolate(mode="bilinear", align_corners=False)` of `[B, H, W, C]` to `[B, h, w, C]`."""
    return _lerp(x, h, w, aligned=False)


def resize(x: mx.array, h: int, w: int) -> mx.array:
    """`F.interpolate(mode="bilinear", align_corners=True)` of `[B, H, W, C]` to `[B, h, w, C]`."""
    return _lerp(x, h, w, aligned=True)


@functools.lru_cache(maxsize=64)
def _area_taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Source indices `[n_out, T]` and float32 weights of OpenCV's `INTER_AREA` (shrinking) along one axis."""
    scale = n_in / n_out
    rows: list[list[tuple[int, float]]] = []
    for o in range(n_out):
        f1 = o * scale
        f2 = f1 + scale
        cell = min(scale, n_in - f1)
        s2 = min(math.floor(f2), n_in - 1)
        s1 = min(math.ceil(f1), s2)
        row = []
        if s1 - f1 > AREA_EPS:
            row.append((s1 - 1, (s1 - f1) / cell))
        row += [(s, 1.0 / cell) for s in range(s1, s2)]
        if f2 - s2 > AREA_EPS:
            row.append((s2, min(f2 - s2, 1.0, cell) / cell))
        rows.append(row)
    t = max(len(r) for r in rows)
    pad = [r + [(0, 0.0)] * (t - len(r)) for r in rows]
    return np.array([[s for s, _ in r] for r in pad], np.int32), np.array([[w for _, w in r] for r in pad], np.float32)


def area(x: mx.array, h: int, w: int) -> mx.array:
    """OpenCV's `cv2.resize(INTER_AREA)` of a float32 `[B, C, H, W]` to `[B, C, h, w]` (a shrink on both axes)."""
    for axis, n in ((3, w), (2, h)):
        idx, wts = _area_taps(x.shape[axis], n)
        b, c = x.shape[:2]
        g = mx.take(x, mx.array(idx.reshape(-1)), axis=axis)  # [..., n * T, ...]
        if axis == 3:  # noqa: PLR2004 - the width axis
            x = (g.reshape(b, c, x.shape[2], n, -1) * mx.array(wts)).sum(axis=4)
        else:
            x = (g.reshape(b, c, n, -1, x.shape[3]) * mx.array(wts)[:, :, None]).sum(axis=3)
    return x


def _conv(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    return mx.conv2d(x, p[k + ".weight"], padding=1) + p[k + ".bias"]


def _unit(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """`ResidualConvUnit`: x + conv2(relu(conv1(relu(x))))."""
    y = _conv(p, k + ".conv1", mx.maximum(x, 0))
    return x + _conv(p, k + ".conv2", mx.maximum(y, 0))


def _fuse(  # noqa: PLR0913, PLR0917 - the block's pieces
    p: dict[str, mx.array],
    k: str,
    x: mx.array,
    skip: mx.array | None,
    size: tuple[int, int],
    prompt: mx.array,
    up: dav2.Resize,
) -> mx.array:
    """`PromptFusionBlock`: (x + unit1(skip)) -> unit2 -> + prompt branch -> resize -> 1x1 convolution.

    The 1x1 convolution runs before the resize (both linear, on different axes), as in the DPT head.
    """
    if skip is not None:
        x = x + _unit(p, k + ".unit1", skip)
    x = _unit(p, k + ".unit2", x)
    d = bilinear(prompt, x.shape[1], x.shape[2])
    d = _conv(p, k + ".depth0", d)
    d = _conv(p, k + ".depth1", mx.maximum(d, 0))
    x = x + _conv(p, k + ".depth2", mx.maximum(d, 0))
    return up(mx.addmm(p[k + ".out.bias"], x, p[k + ".out.weight"]), *size)


def forward(  # noqa: PLR0913, PLR0917 - the network's pieces
    p: dict[str, mx.array],
    arch: str,
    x: mx.array,
    prompt: mx.array,
    table: mx.array,
    up: dav2.Resize = resize,
) -> mx.array:
    """Normalised `[B, 3, h, w]` and the `[0, 1]` prompt `[B, h', w', 1]` -> float32 sigmoid map `[B, h, w]`."""
    h0, w0 = x.shape[2] // PATCH, x.shape[3] // PATCH
    feats = [t[:, 1:] for t in dinov2_layers(p, HEADS[arch], x, table, LAYERS[arch])]
    prompt = prompt.astype(feats[0].dtype)
    m = levels(p, feats, h0, w0)
    size = [(a.shape[1], a.shape[2]) for a in m]
    y = tap("refinenet4", _fuse(p, "head.fuse3", m[3], None, size[2], prompt, up))
    y = tap("refinenet3", _fuse(p, "head.fuse2", y, m[2], size[1], prompt, up))
    y = tap("refinenet2", _fuse(p, "head.fuse1", y, m[1], size[0], prompt, up))
    y = tap("refinenet1", _fuse(p, "head.fuse0", y, m[0], (2 * size[0][0], 2 * size[0][1]), prompt, up))
    y = up(tap("output_conv1", _conv(p, "head.out1", y)), h0 * PATCH, w0 * PATCH)
    y = mx.maximum(_conv(p, "head.out2", y), 0).astype(mx.float32)
    return mx.sigmoid((y @ p["head.out3.weight"] + p["head.out3.bias"])[..., 0])


class Engine:
    """The MLX network of one loaded model: converted weights, position tables and the compiled forward."""

    def __init__(self, p32: dict[str, mx.array], arch: str, dtype: str, up: dav2.Resize = resize) -> None:
        """Cast the float32 parameters of `prepare` (`p32`, emptied) to the run dtype."""
        self.dtype = getattr(mx, dtype)
        host = {k: np.array(p32.pop(k)) for k in HOST}
        self.pos, self.cls, self.bias = host["pos.grid"], host["pos.cls"], host["patch.bias"]  # fp32, as upstream
        self.p = {k: v if dav2.fp32(k) else v.astype(self.dtype) for k, v in p32.items()}
        p32.clear()
        mx.eval(self.p)

        def run(x: mx.array, prompt: mx.array, table: mx.array) -> mx.array:
            return forward(self.p, arch, x, prompt, table, up)

        self.run: Callable[[mx.array, mx.array, mx.array], mx.array] = (
            sized_compile(run) if tuning().compile_steps else run
        )
        self.tables: OrderedDict[tuple[int, int], mx.array] = OrderedDict()

    def table(self, h0: int, w0: int) -> mx.array:
        """`[1 + h0 * w0, C]` in the run dtype (row 0: class token, the rest: positions + patch bias)."""
        key = (h0, w0)
        if key not in self.tables:
            table = mx.array(dinov2_table(self.cls, self.pos, self.bias, h0, w0)).astype(self.dtype)
            mx.eval(table)
            self.tables[key] = table
            while len(self.tables) > TABLES:
                self.tables.popitem(last=False)
        self.tables.move_to_end(key)
        return self.tables[key]

    def __call__(self, image: mx.array, prompt: mx.array) -> mx.array:
        """Normalised `[B, 3, h, w]`, `[0, 1]` prompt `[B, h', w', 1]` -> float32 `[B, h, w]` (lazy)."""
        return self.run(image, prompt, self.table(image.shape[2] // PATCH, image.shape[3] // PATCH))
