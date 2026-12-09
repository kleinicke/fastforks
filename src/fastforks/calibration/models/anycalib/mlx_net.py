"""AnyCalib's network on Apple MLX, channels-last.

The DINOv2 ViT-L/14 of the Depth Anything V2 port (`fastforks.shared.mlx_vit`: the same layers, LayerScale folded)
with the un-normed outputs of blocks 5, 12, 18 and 24, the light DPT decoder (`net.dpt_light_decoder`) and the convex
tangent head (`net.ray_decoder`): for a resized `[B, 3, h, w]` image in `[0, 1]` (both sides multiples of 14) the
tangent coordinates at the optical axis `[B, h, w, 2]` (float32), upsampled 7x by the head's convex combinations of
3x3 patches. The map to unit rays and the camera fit run on the host, as upstream.

Weights are converted as the Depth Anything V2 port does (projections as matmuls, convolutions as `[O, kH, kW, I]`).
float16: weights and activations fp16 (LayerNorm statistics and the softmax of attention in fp32 inside MLX's
kernels), as the torch runner; the convex weights' softmax and the convex combination run in float32, the image
normalisation and the position tables too.
"""

from __future__ import annotations

import functools
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx, tuning
from fastforks._core.np_checkpoint import f64
from fastforks.shared.mlx_vit import EPS, _embed, blocks, dinov2_params, dinov2_table

if TYPE_CHECKING:
    from collections.abc import Callable


LAYOUT = "anycalib-v1"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
PATCH = 14
HEADS = 16  # ViT-L
OUT_BLOCKS = (5, 12, 18, 24)  # upstream's out_index (4, 11, 17, 23), 1-based
UP = 7  # the head's convex upsampling factor
TABLES = 8  # position tables kept (one per grid size, least recently used dropped)
HOST = ("pos.cls", "pos.grid", "patch.bias")  # float32 torch tensors for the position tables
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def fp32(k: str) -> bool:
    """Parameters the conversion cache stores float32 whatever the run dtype."""
    return k in HOST


def prepare(state: dict[str, Any]) -> dict[str, mx.array]:
    """Checkpoint tensors (upstream `AnyCalib` names) -> the float32 arrays `forward` uses."""
    prefix = "backbone.model."
    vit = {k.removeprefix(prefix): state.pop(k) for k in list(state) if k.startswith(prefix)}
    vit.pop("mask_token")
    out = dinov2_params(vit, PATCH)
    out.pop("norm.weight")  # the outputs are read before the final norm
    out.pop("norm.bias")

    def take(k: str) -> np.ndarray:
        return f64(state.pop(k))

    def put(k: str, v: np.ndarray) -> None:
        out[k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    def conv(to: str, frm: str) -> None:
        put(to + ".weight", take(frm + ".weight").transpose(0, 2, 3, 1))
        put(to + ".bias", take(frm + ".bias"))

    def matmul(to: str, frm: str) -> None:
        put(to + ".weight", take(frm + ".weight")[:, :, 0, 0].T)
        put(to + ".bias", take(frm + ".bias"))

    for i in range(4):
        matmul(f"proj{i}", f"decoder.reassemble_blocks.projects.{i}")
        conv(f"conv{i}", f"decoder.convs.{i}")
        for u in (1, 2):
            if i == 0 and u == 1:  # the coarsest block has no fusion unit
                continue
            for c in (0, 2):
                conv(f"fuse{i}.unit{u}.conv{c}", f"decoder.fusion_blocks.{i}.res_conv_unit{u}.conv.{c}")
    conv("project", "decoder.project.0")
    conv("tangent.0", "head.tangent_head.0")
    matmul("tangent.2", "head.tangent_head.2")
    conv("weights.0", "head.upsampling_weights_head.0")
    matmul("weights.2", "head.upsampling_weights_head.2")
    state.pop("backbone.image_mean")  # constants of the card: `MEAN` / `STD`
    state.pop("backbone.image_std")
    return out


@functools.lru_cache(maxsize=64)
def _taps(n_in: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear x2 (`align_corners=False`, scale factor 2) taps of one axis: `(i0, i1, weight of i1)`, as torch's."""
    src = np.maximum((np.arange(2 * n_in, dtype=np.float32) + np.float32(0.5)) / np.float32(2) - np.float32(0.5), 0)
    i0 = np.minimum(np.floor(src).astype(np.int32), n_in - 1)
    return i0, np.minimum(i0 + 1, n_in - 1), (src - i0).astype(np.float32)


def upsample2(x: mx.array) -> mx.array:
    """`F.interpolate(scale_factor=2, mode="bilinear", align_corners=False)` of `[B, H, W, C]`."""
    for axis in (1, 2):
        i0, i1, t = _taps(x.shape[axis])
        shape = [1, 1, 1, 1]
        shape[axis] = len(t)
        a = mx.take(x, mx.array(i0), axis=axis)
        x = a + (mx.take(x, mx.array(i1), axis=axis) - a) * mx.array(t.reshape(shape)).astype(x.dtype)
    return x


def _conv(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    return mx.conv2d(x, p[k + ".weight"], padding=1) + p[k + ".bias"]


def _unit(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """`ResidualConvUnit`: x + relu(conv2(relu(conv1(x))))."""
    y = mx.maximum(_conv(p, k + ".conv0", x), 0)
    return x + mx.maximum(_conv(p, k + ".conv2", y), 0)


def decode(p: dict[str, mx.array], feats: list[mx.array], h0: int, w0: int) -> mx.array:
    """Block outputs (patch tokens `[B, h0 * w0, 1024]`) -> the decoder's `[B, 2 h0, 2 w0, 256]`."""
    b = feats[0].shape[0]
    maps = []
    for i, t in enumerate(feats):
        y = mx.addmm(p[f"proj{i}.bias"], t, p[f"proj{i}.weight"]).reshape(b, h0, w0, -1)
        maps.append(_conv(p, f"conv{i}", upsample2(y)))
    out = _unit(p, "fuse0.unit2", maps[3])
    for i in range(1, 4):
        out = _unit(p, f"fuse{i}.unit2", _unit(p, f"fuse{i}.unit1", maps[3 - i]) + out)
    return mx.maximum(_conv(p, "project", out), 0)


def head(p: dict[str, mx.array], x: mx.array) -> mx.array:
    """Decoder features `[B, h, w, 256]` -> float32 tangent coordinates `[B, 7 h, 7 w, 2]` (convex upsampling)."""
    b, h, w, _ = x.shape
    t = mx.addmm(p["tangent.2.bias"], mx.maximum(_conv(p, "tangent.0", x), 0), p["tangent.2.weight"])
    t = t.astype(mx.float32)
    wt = mx.addmm(p["weights.2.bias"], mx.maximum(_conv(p, "weights.0", x), 0), p["weights.2.weight"])
    wt = mx.softmax(wt.astype(mx.float32).reshape(b, h, w, 9, UP * UP), axis=3)  # over the 9 patch positions
    tp = mx.pad(t, [(0, 0), (1, 1), (1, 1), (0, 0)])
    nine = mx.stack([tp[:, i : i + h, j : j + w] for i in range(3) for j in range(3)], axis=-1)  # [B, h, w, 2, 9]
    up = (nine @ wt).reshape(b, h, w, 2, UP, UP)
    return up.transpose(0, 1, 4, 2, 5, 3).reshape(b, h * UP, w * UP, 2)


class Engine:
    """The MLX network of one loaded model: converted weights, position tables and the forward."""

    def __init__(self, p32: dict[str, mx.array], dtype: str) -> None:
        """Cast the float32 parameters of `prepare` (`p32`, emptied) to the run dtype."""
        self.dtype = getattr(mx, dtype)
        host = {k: np.array(p32.pop(k)) for k in HOST}
        self.pos, self.cls, self.bias = host["pos.grid"], host["pos.cls"], host["patch.bias"]  # fp32, as upstream
        self.p = {k: v.astype(self.dtype) for k, v in p32.items()}
        p32.clear()
        mx.eval(self.p)
        self.mean = mx.array(np.asarray(MEAN, np.float32).reshape(1, 3, 1, 1))
        self.std = mx.array(np.asarray(STD, np.float32).reshape(1, 3, 1, 1))

        self.compiled: dict[tuple[int, int], Callable[..., mx.array]] = {}
        self.tables: OrderedDict[tuple[int, int], mx.array] = OrderedDict()

    def table(self, h0: int, w0: int) -> mx.array:
        """`[1 + h0 * w0, C]` in the run dtype: row 0 = cls token + its position, the rest = positions + patch bias."""
        key = (h0, w0)
        if key not in self.tables:
            table = mx.array(dinov2_table(self.cls, self.pos, self.bias, h0, w0)).astype(self.dtype)
            mx.eval(table)
            self.tables[key] = table
            while len(self.tables) > TABLES:
                self.tables.popitem(last=False)
        self.tables.move_to_end(key)
        return self.tables[key]

    def __call__(self, image: mx.array) -> mx.array:
        """`[B, 3, h, w]` float32 in `[0, 1]` -> float32 tangent coordinates `[B, h, w, 2]` (lazy)."""
        h0, w0 = image.shape[2] // PATCH, image.shape[3] // PATCH
        x = (image - self.mean) / self.std
        _, hs = blocks(
            self.p, max(OUT_BLOCKS), HEADS, EPS, _embed(self.p, x, self.table(h0, w0)), OUT_BLOCKS, bounded=True
        )
        feats = [h[:, 1:] for h in hs]
        if not tuning().compile_steps:
            return head(self.p, decode(self.p, feats, h0, w0))
        fn = self.compiled.get((h0, w0))
        if fn is None:  # one trace per grid: the decoder's shapes are static
            if len(self.compiled) >= TABLES:  # a dropped function takes its trace and constants with it
                self.compiled.clear()
            fn = self.compiled[h0, w0] = mx.compile(lambda *f: head(self.p, decode(self.p, list(f), h0, w0)))
        return fn(*feats)
