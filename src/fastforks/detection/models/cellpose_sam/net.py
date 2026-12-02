"""Cellpose-SAM network (upstream `cellpose.vit.CPSAM`, eval): SAM ViT-L encoder at patch 8, all blocks global.

Upstream builds segment-anything's ViT-L `ImageEncoderViT` (1024 x 1024 input, patch 16, 14 x 14 windows), then
subsamples the patch kernel to 8 x 8, the position embedding to 32 x 32 and sets every block's window to 0, so all 24
blocks attend globally over the 32 x 32 tokens of a 256 x 256 tile. The relative-position tables keep their trained
lengths (27 windowed, 127 global) and are linearly resized to 63 (`get_rel_pos`); here once at load, not per call.
The head is a 1 x 1 conv to 3 x 8 x 8 channels and a transposed conv with an identity kernel (`W2`), i.e. a pixel
shuffle: `[B, 3, 256, 256]` -> `[B, 3, 256, 256]` (`dy`, `dx`, cell-probability logit).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.shared.sam_attention import Rel, attend

from .params import DEPTH, DIM, HEADS, NECK, NOUT, PATCH, TILE, TOKENS  # noqa: F401

GLOBAL = (5, 11, 17, 23)  # fixed: SAM ViT-L global blocks (rel_pos of length 127; the others 27)


class _Attention(nn.Module):
    def __init__(self, rel_len: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.proj = nn.Linear(DIM, DIM)
        self.rel_pos_h = nn.Parameter(torch.zeros(rel_len, DIM // HEADS))
        self.rel_pos_w = nn.Parameter(torch.zeros(rel_len, DIM // HEADS))


class _Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin1 = nn.Linear(DIM, 4 * DIM)
        self.lin2 = nn.Linear(4 * DIM, DIM)


class _Block(nn.Module):
    def __init__(self, rel_len: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM, eps=1e-6)
        self.attn = _Attention(rel_len)
        self.norm2 = nn.LayerNorm(DIM, eps=1e-6)
        self.mlp = _Mlp()

    def forward(self, x: torch.Tensor, rel: Rel) -> torch.Tensor:
        b, h, w, c = x.shape
        qkv = self.attn.qkv(self.norm1(x).reshape(b, h * w, c))
        o = attend(qkv, HEADS, rel, (h, w)).transpose(1, 2).reshape(b, h, w, c)
        x = x + self.attn.proj(o)
        return x + self.mlp.lin2(F.gelu(self.mlp.lin1(self.norm2(x))))


class _LayerNorm2d(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))


class _PatchEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, DIM, PATCH, PATCH)


class _Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = _PatchEmbed()
        self.pos_embed = nn.Parameter(torch.zeros(1, TOKENS, TOKENS, DIM))
        self.blocks = nn.ModuleList(_Block(127 if i in GLOBAL else 27) for i in range(DEPTH))
        self.neck = nn.Sequential(
            nn.Conv2d(DIM, NECK, 1, bias=False),
            _LayerNorm2d(NECK),
            nn.Conv2d(NECK, NECK, 3, padding=1, bias=False),
            _LayerNorm2d(NECK),
        )


def rel_pos(table: torch.Tensor, side: int) -> torch.Tensor:
    """Upstream `get_rel_pos(side, side, table)`: `[L, d]` resized to `2 side - 1` -> `[side, side, d]`."""
    n = 2 * side - 1
    if table.shape[0] != n:
        table = F.interpolate(table.t()[None], size=n, mode="linear")[0].t()
    idx = torch.arange(side)[:, None] - torch.arange(side)[None, :] + side - 1
    return table[idx.to(table.device)]


def onehot_keys(side: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """`[side^2, 2 side]`: key `(kh, kw)` has a 1 in columns `kh` and `side + kw` (`sam_attention.augmented`)."""
    eye = torch.eye(side, device=device, dtype=dtype)
    return torch.cat([eye.repeat_interleave(side, 0), eye.repeat(side, 1)], 1)


class CellposeSAM(nn.Module):
    """`[B, 3, 256, 256]` normalised tiles -> float32 `[B, 3, 256, 256]` (`dy`, `dx`, cell-probability logit)."""

    def __init__(self) -> None:
        """The modules under the checkpoint's names (`encoder.*`, `out`)."""
        super().__init__()
        self.encoder = _Encoder()
        self.out = nn.Conv2d(NECK, NOUT * PATCH**2, 1)
        self.rel: list[Rel] = []

    def prepare(self) -> None:
        """Build the relative-position tables (float32 resize, then the weights' dtype); call after moving."""
        p = self.encoder.pos_embed
        with torch.no_grad():
            onehot = onehot_keys(TOKENS, p.device, p.dtype)
            self.rel = [
                (
                    rel_pos(b.attn.rel_pos_h.float(), TOKENS).to(p.dtype),  # ty: ignore[invalid-argument-type, unresolved-attribute]
                    rel_pos(b.attn.rel_pos_w.float(), TOKENS).to(p.dtype),  # ty: ignore[invalid-argument-type, unresolved-attribute]
                    onehot,
                )
                for b in self.encoder.blocks
            ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flows and cell probability of normalised tiles."""
        x = self.embed(x)
        for blk, rel in zip(self.encoder.blocks, self.rel, strict=True):
            x = blk(x, rel)
        return self.head(x)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Patch embedding + position: normalised tiles -> tokens `[B, 32, 32, 1024]` in the weights' dtype."""
        e = self.encoder
        return e.patch_embed.proj(x.to(e.pos_embed.dtype)).permute(0, 2, 3, 1) + e.pos_embed

    def head(self, x: torch.Tensor) -> torch.Tensor:
        """Neck and the 1 x 1 output convolution: tokens `[B, 32, 32, 1024]` -> float32 `[B, 3, 256, 256]`."""
        n = self.encoder.neck
        y = F.linear(x, n[0].weight.flatten(1))  # ty: ignore[call-non-callable]
        y = F.layer_norm(y, (NECK,), n[1].weight, n[1].bias, 1e-6)  # ty: ignore[invalid-argument-type]
        y = F.conv2d(y.permute(0, 3, 1, 2), n[2].weight, padding=1)  # ty: ignore[no-matching-overload]
        y = F.layer_norm(y.permute(0, 2, 3, 1), (NECK,), n[3].weight, n[3].bias, 1e-6)  # ty: ignore[invalid-argument-type]
        y = F.linear(y, self.out.weight.flatten(1), self.out.bias)  # the 1 x 1 out conv, channels last
        return F.pixel_shuffle(y.permute(0, 3, 1, 2), PATCH).float()
