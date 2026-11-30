"""The DINOv2 ViT-B/14 trunk of the retrieval families on Apple MLX (`mlx_net` of BoQ and MegaLoc).

`Trunk` holds the converted backbone arrays (`fastforks.shared.mlx_vit` layout, from `prepare_trunk`) and the patch
position tables, and runs the blocks one in flight. The upstream hub backbone: interpolation offset 0.1, no
antialiasing in the position table (as `Engine` of the DINOv2 family without registers).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_vit

if TYPE_CHECKING:
    import torch

PATCH = 14
FP32 = ("pos.cls", "pos.grid", "patch.bias")  # the position table is built in float32, as upstream interpolates it
TABLES = 4  # position tables kept (one per grid size)


def prepare_trunk(state: dict[str, torch.Tensor], prefix: str) -> dict[str, mx.array]:
    """The backbone tensors under `prefix` (taken out of `state`) -> `mlx_vit.dinov2_params`' float32 arrays."""
    bb = {k.removeprefix(prefix): state.pop(k) for k in list(state) if k.startswith(prefix)}
    return mlx_vit.dinov2_params(bb, PATCH)


class Trunk:
    """DINOv2 ViT-B/14 on `[B, 3, H, W]` normalised images: the tokens after the last block, optionally normed."""

    def __init__(self, p: dict[str, mx.array], dtype: str) -> None:
        """`p`: the converted arrays (run dtype, `FP32` names float32); the backbone's keys are taken out of it."""
        self.dtype = getattr(mx, dtype)
        self.pos = {k: np.array(p.pop(k)) for k in FP32}
        self.p = {k: p.pop(k) for k in list(p) if k.startswith(("blocks.", "patch.", "norm."))}
        mx.eval(self.p)
        self.depth = mlx_vit.depth_of(self.p)
        self.heads = self.p["blocks.0.qkv.bias"].shape[0] // 3 // 64
        self.tables: OrderedDict[tuple[int, int], mx.array] = OrderedDict()

    def table(self, h: int, w: int) -> mx.array:
        """`[1 + h * w, C]` in the run dtype: row 0 = cls + its position, the rest = positions + patch bias."""
        if (h, w) not in self.tables:
            t = mlx_vit.dinov2_table(self.pos["pos.cls"], self.pos["pos.grid"], self.pos["patch.bias"], h, w, 0.1)
            self.tables[h, w] = mx.array(t).astype(self.dtype)
            mx.eval(self.tables[h, w])
            while len(self.tables) > TABLES:
                self.tables.popitem(last=False)
        self.tables.move_to_end((h, w))
        return self.tables[h, w]

    def tokens(self, x: mx.array, *, norm: bool) -> mx.array:
        """Normalised `[B, 3, H, W]` -> tokens `[B, 1 + h * w, C]` (cls first), through the final norm if `norm`."""
        h, w = x.shape[2] // PATCH, x.shape[3] // PATCH
        table = self.table(h, w)
        p = self.p
        t = mlx_vit.patches(x.astype(self.dtype), PATCH) @ p["patch.weight"] + table[1:]
        cls = mx.broadcast_to(table[:1], (x.shape[0], 1, t.shape[-1]))
        t, _ = mlx_vit.blocks(
            p, self.depth, self.heads, mlx_vit.EPS, mx.concatenate([cls, t], axis=1), (), bounded=True
        )
        return auto_layer_norm(t, p["norm.weight"], p["norm.bias"], mlx_vit.EPS) if norm else t


def to_host(a: mx.array) -> np.ndarray:
    """Evaluate `a` and copy it to the host as float32 NumPy."""
    a = a.astype(mx.float32)
    mx.eval(a)
    return np.array(a)


__all__ = ["FP32", "PATCH", "Trunk", "prepare_trunk", "to_host"]
