"""Sapiens2 normal network (Sapiens2 ViT + `NormalHead`) with the state-dict names of the released safetensors.

Ported from facebookresearch/sapiens2 (`sapiens/backbones/standalone/sapiens2.py`,
`sapiens/dense/src/models/heads/normal_head.py`; Sapiens2 License, see LICENSE):

- backbone: 16 x 16 patch conv, a class token and 8 storage tokens in front of the patch tokens, no position table but
  2D RoPE on the patch tokens (bfloat16 sin / cos as upstream computes them, `periods` read from the checkpoint);
  pre-norm blocks with RMSNorm (eps 1e-6), attention with separate q / k / v projections, per-head RMSNorm of q and k,
  grouped KV heads (half the heads) in all but the first and last 8 blocks, LayerScale on the attention output and a
  SwiGLU MLP; a final RMSNorm
- decode head: a 3 x 3 conv + InstanceNorm + SiLU, 4 x (3 x 3 conv to 4 x the width + PixelShuffle(2) + InstanceNorm +
  SiLU), 3 x (3 x 3 conv + InstanceNorm + SiLU), a 1 x 1 conv to 3 channels; InstanceNorm without affine parameters
  (eps 1e-5)

Normals (not unit length) come out at the input size (16x upsampling of the 1/16 tokens).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

RMS_EPS = 1e-6  # fixed: nn.RMSNorm eps of every Sapiens2 norm
IN_EPS = 1e-5  # fixed: torch InstanceNorm2d default (NormalHead norm)
PATCH = 16  # fixed: patch size of every Sapiens2 ViT
EXTRA_TOKENS = 9  # fixed: class token + 8 storage tokens in front of the patch tokens
MHSA_EDGE = 8  # fixed: the first and last 8 blocks use full multi-head attention, the others half the KV heads
KERNEL = 3  # fixed: NormalHead conv kernel (padding 1)
SHUFFLE = 2  # fixed: NormalHead PixelShuffle factor per upsampling block
ROPE_DTYPE = torch.bfloat16  # fixed: upstream `pos_embed_rope_dtype="bf16"`: sin / cos and the q / k rotation in bf16


@dataclass(frozen=True)
class Arch:
    """Network shape (card `[params]`)."""

    embed_dim: int
    depth: int
    num_heads: int
    grid: tuple[int, int]  # token grid of the network input (input size / 16)
    upsample: tuple[int, ...]  # decode head upsampling-block widths (after the PixelShuffle)
    convs: tuple[int, ...]  # decode head 3 x 3 conv widths


def kv_heads(a: Arch, i: int) -> int:
    """KV heads of block `i`."""
    return a.num_heads if i < MHSA_EDGE or i >= a.depth - MHSA_EDGE else a.num_heads // 2


def rope_tables(periods: torch.Tensor, gh: int, gw: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream `RopePositionEmbedding.forward` ("separate" coords) in bf16: (sin, cos) `[gh gw, head_dim]`."""
    dd = {"device": periods.device, "dtype": ROPE_DTYPE}
    ch, cw = torch.arange(0.5, gh, **dd) / gh, torch.arange(0.5, gw, **dd) / gw  # ty: ignore[no-matching-overload]
    coords = torch.stack(torch.meshgrid(ch, cw, indexing="ij"), dim=-1).flatten(0, 1) * 2.0 - 1.0
    angles = (2 * math.pi * coords[:, :, None] / periods.to(ROPE_DTYPE)[None, None, :]).flatten(1, 2).tile(2)
    return torch.sin(angles), torch.cos(angles)


def apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    """Rotate the patch tokens of `[B, h, N, d]` in bf16 (the extra tokens stay), back in `x`'s dtype."""
    dtype = x.dtype
    x = x.to(ROPE_DTYPE)
    p = x[:, :, EXTRA_TOKENS:]
    x1, x2 = p.chunk(2, dim=-1)
    p = p * cos + torch.cat([-x2, x1], dim=-1) * sin
    return torch.cat((x[:, :, :EXTRA_TOKENS], p), dim=-2).to(dtype)


class LayerScale(nn.Module):
    """Per-channel output scale (`gamma.weight`)."""

    def __init__(self, dim: int) -> None:
        """The scale vector."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))


class Attention(nn.Module):
    """Upstream `GroupedQueryAttention` (q / k RMSNorm, RoPE, grouped KV heads, LayerScale)."""

    def __init__(self, dim: int, heads: int, kv: int) -> None:
        """Projections, q / k norms, output scale."""
        super().__init__()
        self.heads, self.kv, hd = heads, kv, dim // heads
        self.wq = nn.Linear(dim, dim)
        self.wk = nn.Linear(dim, kv * hd)
        self.wv = nn.Linear(dim, kv * hd)
        self.q_norm = nn.RMSNorm(hd, eps=RMS_EPS)
        self.k_norm = nn.RMSNorm(hd, eps=RMS_EPS)
        self.proj = nn.Linear(dim, dim)
        self.gamma = LayerScale(dim)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """`[B, N, C]` -> `[B, N, C]`."""
        b, n, c = x.shape
        hd = c // self.heads
        q = self.q_norm(self.wq(x).view(b, n, self.heads, hd).transpose(1, 2))
        k = self.k_norm(self.wk(x).view(b, n, self.kv, hd).transpose(1, 2))
        v = self.wv(x).view(b, n, self.kv, hd).transpose(1, 2)
        if self.kv != self.heads:
            k = k.repeat_interleave(self.heads // self.kv, dim=1)
            v = v.repeat_interleave(self.heads // self.kv, dim=1)
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out) * self.gamma.weight


class Ffn(nn.Module):
    """Upstream `SwiGLUFFN` (no LayerScale in the released configs)."""

    def __init__(self, dim: int) -> None:
        """Hidden width 4 x `dim` (`w12` packs both gates)."""
        super().__init__()
        self.w12 = nn.Linear(dim, dim * 8)
        self.w3 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """SiLU(x1) x2 -> w3."""
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class Layer(nn.Module):
    """Upstream `TransformerEncoderLayer2` (pre-norm)."""

    def __init__(self, dim: int, heads: int, kv: int) -> None:
        """Norms, attention, MLP."""
        super().__init__()
        self.ln1 = nn.RMSNorm(dim, eps=RMS_EPS)
        self.attn = Attention(dim, heads, kv)
        self.ln2 = nn.RMSNorm(dim, eps=RMS_EPS)
        self.ffn = Ffn(dim)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """One block."""
        x = x + self.attn(self.ln1(x), rope)
        return x + self.ffn(self.ln2(x))


class PatchEmbed(nn.Module):
    """Upstream `PatchEmbed` (`projection`)."""

    def __init__(self, dim: int) -> None:
        """The patch conv."""
        super().__init__()
        self.projection = nn.Conv2d(3, dim, PATCH, PATCH)


class Rope(nn.Module):
    """Upstream `RopePositionEmbedding`: only its `periods` buffer (bf16 in the checkpoint)."""

    def __init__(self, head_dim: int) -> None:
        """The `[head_dim / 4]` periods."""
        super().__init__()
        self.register_buffer("periods", torch.empty(head_dim // 4, dtype=ROPE_DTYPE))


class Backbone(nn.Module):
    """Upstream `Sapiens2` with `out_type="featmap"` (class + storage tokens, final norm `ln1`)."""

    def __init__(self, a: Arch) -> None:
        """Patch embedding, extra tokens, RoPE periods, blocks, final norm."""
        super().__init__()
        self.patch_embed = PatchEmbed(a.embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, a.embed_dim))
        self.storage_tokens = nn.Parameter(torch.zeros(1, EXTRA_TOKENS - 1, a.embed_dim))
        self.rope_embed = Rope(a.embed_dim // a.num_heads)
        self.blocks = nn.ModuleList(Layer(a.embed_dim, a.num_heads, kv_heads(a, i)) for i in range(a.depth))
        self.ln1 = nn.RMSNorm(a.embed_dim, eps=RMS_EPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised image `[B, 3, 16 gh, 16 gw]` -> feature map `[B, C, gh, gw]`."""
        t = self.patch_embed.projection(x)
        b, c, gh, gw = t.shape
        t = t.flatten(2).transpose(1, 2)
        extra = torch.cat((self.cls_token, self.storage_tokens), dim=1).expand(b, -1, -1).to(t.dtype)
        t = torch.cat((extra, t), dim=1)
        rope = rope_tables(self.rope_embed.periods, gh, gw)  # ty: ignore[invalid-argument-type]
        for layer in self.blocks:
            t = layer(t, rope)
        return self.ln1(t)[:, EXTRA_TOKENS:].reshape(b, gh, gw, c).permute(0, 3, 1, 2)


def _norm_act(ch: int) -> list[nn.Module]:
    return [nn.InstanceNorm2d(ch, eps=IN_EPS), nn.SiLU()]  # no affine, no running stats


def _conv(i: int, o: int) -> nn.Conv2d:
    return nn.Conv2d(i, o, KERNEL, padding=KERNEL // 2)


class DecodeHead(nn.Module):
    """Upstream `NormalHead`: input conv, upsampling blocks, convs, `conv_normal` (Sequential indices as upstream)."""

    def __init__(self, a: Arch) -> None:
        """Layers of the card's widths."""
        super().__init__()
        c = a.embed_dim
        ins = (c, *a.upsample[:-1])
        self.ups: list[nn.Conv2d] = [  # typed views of the Sequentials (not registered twice)
            _conv(i, o * SHUFFLE * SHUFFLE) for i, o in zip(ins, a.upsample, strict=True)
        ]
        ins = (a.upsample[-1], *a.convs[:-1])
        self.convs: list[nn.Conv2d] = [_conv(i, o) for i, o in zip(ins, a.convs, strict=True)]
        self.input_conv = nn.Sequential(_conv(c, c), *_norm_act(c))
        self.upsample_blocks = nn.Sequential(
            *(
                nn.Sequential(u, nn.PixelShuffle(SHUFFLE), *_norm_act(o))
                for u, o in zip(self.ups, a.upsample, strict=True)
            )
        )
        self.conv_layers = nn.Sequential(*(m for v in self.convs for m in (v, *_norm_act(v.out_channels))))
        self.conv_normal = nn.Conv2d(a.convs[-1], 3, 1)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        """Feature map -> normals (not unit length) at 16 x its size."""
        return self.conv_normal(self.conv_layers(self.upsample_blocks(self.input_conv(f))))


class Sapiens2(nn.Module):
    """Upstream `NormalEstimator` (same state-dict names)."""

    def __init__(self, a: Arch) -> None:
        """Untrained network of shape `a`."""
        super().__init__()
        self.backbone: Backbone = Backbone(a)
        self.decode_head: DecodeHead = DecodeHead(a)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised `[B, 3, H, W]` (multiples of 16) -> normals `[B, 3, H, W]` (upstream's frame, not unit length)."""
        return self.decode_head(self.backbone(x))
