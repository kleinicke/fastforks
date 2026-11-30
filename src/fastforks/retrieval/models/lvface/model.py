"""LVFace runners: the authors' ViT face encoder (`backbones/vit.py`, bytedance/LVFace) re-implemented for inference.

Inference as the authors' `inference_onnx.py`: an aligned face crop resized to 112 x 112 (bilinear, no antialiasing,
as `cv2.resize`), RGB normalised to `[-1, 1]`; a ViT with 9 x 9 patches (12 x 12 tokens, learned position table, no cls
token, ReLU6 MLP, attention scale `head_dim ** -0.5`), a final LayerNorm, all tokens flattened and projected by
`Linear -> BatchNorm1d -> Linear -> BatchNorm1d` to 512 values, L2-normalised here (the cosine similarity of two
descriptors is their dot product; the authors' code compares the raw features by cosine similarity, the same number).
The training-time token masking is dropped.

`portable`: plain PyTorch, float32 or float16 (SDPA attention).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import load_strict
from fastforks.retrieval._runner import Forward, Runner, scale
from fastforks.shared import mlx_wrap

if TYPE_CHECKING:
    from fastforks.retrieval._runner import Context


@dataclass(frozen=True)
class Params:
    """Variant `params`.

    Attributes:
        size: Network input side (square).
        dim: Descriptor size.
        embed: Token width.
        depth: Transformer blocks.
        heads: Attention heads.
    """

    size: int
    dim: int
    embed: int
    depth: int
    heads: int


_PATCH = 9  # fixed: the authors' patch size (the position table and the feature head are sized for 12 x 12 tokens)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(b, n, c))


class _Mlp(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu6(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _Mlp(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _PatchEmbed(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, _PATCH, _PATCH)


class LVFaceNet(nn.Module):
    """Upstream `VisionTransformer` (eval): `[B, 3, size, size]` -> raw features `[B, dim]`."""

    def __init__(self, p: Params) -> None:
        """Build the network for the variant's `params`."""
        super().__init__()
        tokens = (p.size // _PATCH) ** 2
        self.patch_embed = _PatchEmbed(p.embed)
        self.pos_embed = nn.Parameter(torch.zeros(1, tokens, p.embed))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, p.embed))  # training-time masking only; kept to load strictly
        self.blocks = nn.ModuleList(_Block(p.embed, p.heads) for _ in range(p.depth))
        self.norm = nn.LayerNorm(p.embed)
        self.feature = nn.Sequential(
            nn.Linear(p.embed * tokens, p.embed, bias=False),
            nn.BatchNorm1d(p.embed, eps=2e-5),
            nn.Linear(p.embed, p.dim, bias=False),
            nn.BatchNorm1d(p.dim, eps=2e-5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Raw (not normalised) features."""
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.feature(self.norm(x).flatten(1))


class Portable(Runner):
    """Plain PyTorch, float32 or float16 (SDPA attention)."""

    Params = Params
    dtypes = ("float32", "float16")
    batch = None

    def __init__(self, ctx: Context) -> None:
        """Build the network and load the checkpoint strictly."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        self.net = _network(ctx).to(ctx.device, self.dtype)

    def _features(self, image: torch.Tensor) -> torch.Tensor:
        s = self.ctx.params.size
        x = F.interpolate(image, (s, s), mode="bilinear", align_corners=False)
        return F.normalize(self.net(scale(x, self.ctx.io).to(self.dtype)).float(), dim=-1)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Descriptors `[B, dim]` float32 of `[B, 3, H, W]` RGB in `[0, 1]`."""
        return {"descriptor": self._features(image)}

    def module(self) -> torch.nn.Module:
        """The network with its pre-processing: `[B, 3, H, W]` in `[0, 1]` -> descriptors `[B, dim]`."""
        return Forward(self.net, lambda _net, image: self._features(image))


def _skeleton(p: Params) -> LVFaceNet:
    """The network of `p` without weights."""
    return LVFaceNet(p)


def _network(ctx: Context) -> LVFaceNet:
    """The upstream network with the checkpoint (float32, CPU)."""
    net = _skeleton(ctx.params)
    load_strict(net, ctx.state_dict(), f"{ctx.variant.ref} checkpoint")
    return net.eval()


class _MlxPortable(Portable):
    """Apple MLX: the network written in MLX operations (`mlx_net`)."""

    module = Runner.module  # the MLX network is not exportable

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        Runner.__init__(self, ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        p = ctx.params
        norm = (tuple(ctx.io.mean), tuple(ctx.io.std))
        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.Engine(net, ctx.dtype, p.size, norm),
            real=lambda: _network(ctx),
            skeleton=lambda: _skeleton(p),
            sources=mlx_net.SOURCES,
        )
        self.net = None

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Descriptors `[B, dim]` float32 of `[B, 3, H, W]` RGB in `[0, 1]`."""
        from fastforks._core.mlx import to_mx, to_torch  # noqa: PLC0415 - imports mlx

        return {"descriptor": to_torch(self.mlx(to_mx(image.float())))}


RUNNERS = {"portable": Portable, "portable_mlx": _MlxPortable}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
