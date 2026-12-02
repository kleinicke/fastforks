"""DINOv2 + folded linear head on MLX: crops `[B, 3, h, w]` to patch logits `[B, gh, gw, 150]`, no torch on a hit."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from fastforks._core.mlx import converted, mx
from fastforks.shared import mlx_vit

if TYPE_CHECKING:
    from fastforks.segmentation._runner import Context

HEADS = {"vits": 6, "vitb": 12, "vitl": 16}
LAYOUT = "dinov2-linear-v1"
PATCH = 14
OFFSET = 0.1  # the hub checkpoints' position interpolation


def _build(ctx: Context) -> dict[str, mx.array]:
    """The float32 arrays (a cache miss): the backbone's, plus the head folded into `[C, 150]` and `[150]`."""
    from fastforks._core.mlx import to_mx  # noqa: PLC0415 - torch tensors in

    from .model import _head  # noqa: PLC0415 - imports torch

    p = mlx_vit.dinov2_params(ctx.state_dict(0), PATCH)
    weight, bias = _head(ctx)
    p["head.weight"], p["head.bias"] = to_mx(weight.T.contiguous()), to_mx(bias)
    return p


class MlxLinear:
    """The DINOv2 ViT with the authors' linear head."""

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights."""
        p = converted(ctx, LAYOUT, lambda: _build(ctx), dtype=ctx.dtype, fp32=mlx_vit.DINO_FP32)
        self.dtype = getattr(mx, ctx.dtype)
        self.weight, self.bias = p.pop("head.weight").astype(self.dtype), p.pop("head.bias").astype(self.dtype)
        self.engine = mlx_vit.DinoEngine(p, ctx.dtype, HEADS[ctx.params.arch], OFFSET, antialias=False)
        mx.eval(self.weight, self.bias)

    def low(self, x: mx.array) -> mx.array:
        """Normalised crops `[B, 3, h, w]` -> patch logits `[B, gh, gw, 150]`: zero-padded to the patch, centred."""
        h, w = x.shape[-2:]
        ph, pw = math.ceil(h / PATCH) * PATCH - h, math.ceil(w / PATCH) * PATCH - w
        y = mx.pad(x, [(0, 0), (0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)])
        gh, gw = (h + ph) // PATCH, (w + pw) // PATCH
        e = self.engine
        last, *_ = mlx_vit._feature_forward(e.p, e.depth, e.heads, (), y, e.table(gh, gw))  # noqa: SLF001
        tokens = last[:, 1 + e.registers :].astype(self.dtype)
        return mx.addmm(self.bias, tokens, self.weight).reshape(x.shape[0], gh, gw, -1)
