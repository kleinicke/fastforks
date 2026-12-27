"""RoMa v2's two ViTs on the CUDA kernels of our DINOv3 (`features.models.dinov3`), in fp16.

The descriptor is a frozen DINOv3 ViT-L, the matcher's transformer has the same blocks. fp16 rounds 8 times finer than
upstream's bf16 and has kernels that sum twice as fast; its smaller range needs the residual streams divided by 8.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import torch
from torch import nn

from fastforks.features.models.dinov3 import model as dino
from fastforks.features.models.dinov3.config import PATCH, REGISTERS
from fastforks.features.models.dinov3.native import backbone_periods, backbone_state
from fastforks.features.models.dinov3.params import Params

from .net.vit.rope import RopePositionEmbedding

if TYPE_CHECKING:
    from fastforks.matching._runner import Context

_MATCHER = "matcher.mv_vit."
_LAYERS = 12, 18  # fixed: the blocks whose outputs the descriptor returns


def _vit(ctx: Context, arch: str, state: dict[str, torch.Tensor]) -> dino.Kernels:
    params = Params(arch=arch, fp16_accumulate=False)
    return dino.Kernels(dataclasses.replace(ctx, params=params, user_state=state, dtype="float16"))


class Descriptor(nn.Module):
    """`net.dinov3.DinoVisionTransformer`: the normed patch tokens `[B, H, W, 1024]` of blocks 12 and 18."""

    def __init__(self, ctx: Context, sd: dict[str, torch.Tensor]) -> None:
        """Build it from the `f.*` tensors of the checkpoint `sd`."""
        super().__init__()
        self.runner = _vit(ctx, "vitl16-18", backbone_state(sd, "f."))
        self.runner.net.periods = backbone_periods(sd, "f.")

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Normalised `[B, 3, 16 H, 16 W]` images."""
        h, w = x.shape[-2] // PATCH, x.shape[-1] // PATCH
        with torch.autocast("cuda", enabled=False):
            last, first = self.runner._forward(x, _LAYERS[:1])  # noqa: SLF001
            return [t[:, 1 + REGISTERS :].unflatten(1, (h, w)) for t in (self.runner.net.norm(first), last)]


class MatcherViT(nn.Module):
    """`net.vit.MatchTransformer`: blocks over the tokens of both views and (with RoPE) of each view in turn."""

    projector: tuple[torch.Tensor, torch.Tensor]
    output_projector: tuple[torch.Tensor, torch.Tensor]

    def __init__(self, ctx: Context, sd: dict[str, torch.Tensor]) -> None:
        """Build it from the `matcher.mv_vit.*` tensors of the checkpoint `sd`."""
        super().__init__()
        own = {k.removeprefix(_MATCHER): v for k, v in sd.items() if k.startswith(_MATCHER)}
        blocks = {k: v for k, v in own.items() if k.startswith(("blocks.", "norm."))}
        self.runner = _vit(ctx, "vitb16-tokens", backbone_state(blocks, ""))
        scale = self.runner.net.stream_scale
        for name, s in (("projector", scale), ("output_projector", 1.0)):
            pair = ((own[f"{name}.{part}"] / s).to(ctx.device, torch.float16) for part in ("weight", "bias"))
            setattr(self, name, tuple(pair))
        dim, heads = self.runner.cfg.hidden_size, self.runner.cfg.num_heads
        self.rope_embed = RopePositionEmbedding(dim, num_heads=heads, dtype=torch.bfloat16)  # upstream's table

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """`[B, 2, H, W, 2048]` descriptors -> `x_norm_patchtokens` `[B, 2 H W, 1024]`."""
        vit, (b, _, h, w, _) = self.runner, x.shape
        sin, cos = self.rope_embed(H=h, W=w)
        half = cos.shape[1] // 2
        cs = torch.stack((cos[:, :half], sin[:, :half]), 1).float()
        with torch.autocast("cuda", enabled=False):
            t = vit.k.gemm(x.half().flatten(1, 3), *self.projector)
            for i, blk in enumerate(vit.net.blocks()):
                if i % 2:
                    t = vit._block(blk, t.view(2 * b, h * w, -1), i, cs).view(b, 2 * h * w, -1)  # noqa: SLF001
                else:
                    t = vit._block(blk, t, i, None)  # noqa: SLF001
            return {"x_norm_patchtokens": vit.k.gemm(vit.net.norm(t), *self.output_projector)}
