# fastforks: written for fastforks (not vendored).
"""Max-mode forward passes of the SD2 UNet and VAE (fp16, channels-last).

Same modules and weights as `unet.py` / `vae.py`, run functionally: convolutions as cuDNN fp16-accumulate graphs
(`cudnn_hacc`; nearest 2x + conv as one transposed conv), GroupNorm (+ SiLU) on the channels-last map (`group_norm`), no
layout copies around the transformers, their linears as fp16-accumulate `vit_gemm` GEMMs with fused epilogues (packed
q | k | v, bias + residual, GEGLU), the time-embedding projections of every resnet folded into its first conv's bias and
the cross-attention keys / values of the (constant) empty prompt computed once at load.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks.kernels import cudnn_hacc, flash_hacc, group_silu, vit_gemm
from fastforks.shared.up_deconv import up_deconv_weight

from .unet import (
    Attention,
    BasicTransformerBlock,
    DownBlock,
    MidBlock,
    ResnetBlock2D,
    Transformer2DModel,
    UNet2DConditionModel,
    UpBlock,
    timestep_features,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .vae import AttentionBlock, AutoencoderKL


def _group_affine(x: torch.Tensor, m: torch.nn.GroupNorm) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute channel-wise affine terms from the complete GroupNorm feature map."""
    n, c, h, w = x.shape
    g, cg = m.num_groups, c // m.num_groups
    if x.dtype == torch.float16 and x.is_cuda and x.is_contiguous(memory_format=torch.channels_last):
        stats = group_silu.group_stats(x, g, m.eps)  # [n*g, 2] mean, rstd
        mean, rstd = stats[:, 0].view(n, g, 1), stats[:, 1].view(n, g, 1)
        scale = (rstd * m.weight.view(g, cg)).to(x.dtype)
        shift = torch.addcmul(m.bias.view(g, cg), mean.to(x.dtype), scale, value=-1)
        return scale.view(n, c, 1, 1), shift.view(n, c, 1, 1)
    var, mean = torch.var_mean(x.permute(0, 2, 3, 1).reshape(n, h * w, g, cg), dim=(1, 3), correction=0)
    scale = (var + m.eps).rsqrt_()[:, :, None] * m.weight.view(g, cg)
    shift = torch.addcmul(m.bias.view(g, cg), mean[:, :, None], scale, value=-1)
    return scale.view(n, c, 1, 1), shift.view(n, c, 1, 1)


def _affine_silu(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, *, fused: bool, inplace: bool = False
) -> torch.Tensor:
    if fused and (out := group_silu.affine_silu(x, scale, shift, inplace=inplace)) is not None:
        return out
    if inplace:
        return F.silu(torch.addcmul(shift, x, scale, out=x), inplace=True)
    return F.silu(torch.addcmul(shift, x, scale), inplace=True)


def group_norm(x: torch.Tensor, m: torch.nn.GroupNorm, *, silu: bool = False, fused: bool = False) -> torch.Tensor:
    """`m(x)` (then SiLU) on a channels-last fp16 map, without layout copies.

    `F.group_norm` makes a channels-last input contiguous and returns NCHW, which the next conv copies back: two full
    copies per norm (on the full-rate A10 they made the kernels path slower than portable). Here the group statistics
    come from the channels-last view (the reduction accumulates in fp32) and are folded into a per-channel scale and
    shift. Few launches (7 with SiLU): on fast cards (L40S) the kernels forward is launch-bound.
    """
    scale, shift = _group_affine(x, m)
    return _affine_silu(x, scale, shift, fused=fused) if silu else torch.addcmul(shift, x, scale)


FLASH_MIN_TOKENS = 1024
"""Tokens from which the flash kernel beats SDPA (361 tokens: slower; 5766: 1.7x)."""


_ATTN_ROWS = (
    512  # query rows per chunk: the 23k-token VAE maps keep 23 MB of scores instead of the memory-efficient kernel
)


def _long_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Single-head attention with a very wide head (512) as chunked GEMM + softmax + GEMM (2x the fused kernel)."""
    out = torch.empty_like(q)
    scale = q.shape[-1] ** -0.5
    kt = k.transpose(1, 2)
    for i in range(0, q.shape[1], _ATTN_ROWS):
        s = torch.bmm(q[:, i : i + _ATTN_ROWS] * scale, kt)
        torch.bmm(torch.softmax(s, -1), v, out=out[:, i : i + _ATTN_ROWS])
    return out


class _PackedGEGLU(torch.nn.Module):
    """`GEGLU` with its projection rows in the fused GEMM's `[gate; up]` `swiglu_rows` order (same function).

    The block's modules keep working; the fused GEMM and the module share the weights (no second copy).
    """

    def __init__(self, g: torch.nn.Module) -> None:
        super().__init__()
        self.proj = proj = g.proj
        half = proj.out_features // 2  # diffusers GEGLU: `u, gate = proj(x).chunk(2)`
        for name in ("weight", "bias"):
            t = getattr(proj, name).detach()
            setattr(proj, name, torch.nn.Parameter(vit_gemm.swiglu_rows(torch.cat([t[half:], t[:half]])), False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.proj(x).unflatten(-1, (-1, 2, 4)).unbind(-2)
        return up.flatten(-2) * F.gelu(gate.flatten(-2))


def _pack(blk: BasicTransformerBlock) -> torch.Tensor:
    """Pack `blk` for the fused GEMMs once (after any dtype / device conversion) and return its q | k | v weight.

    The self-attention q / k / v linears get views of the packed weight, the feed-forward a `_PackedGEGLU`.
    """
    a = blk.attn1
    if not isinstance(blk.ff.net[0], _PackedGEGLU):
        lins = (a.to_q, a.to_k, a.to_v)
        qkv = torch.cat([lin.weight.detach() for lin in lins])
        for lin, w in zip(lins, qkv.chunk(3), strict=True):
            lin.weight = torch.nn.Parameter(w, requires_grad=False)
        a.register_buffer("qkv", qkv, persistent=False)
        blk.ff.net[0] = _PackedGEGLU(blk.ff.net[0])
    return a.qkv


class Fast:
    """The fp16 channels-last network plus the per-timestep and per-prompt constants."""

    fuse_affine_silu = True
    vae_tile_bytes = 48 << 20  # bound one high-resolution VAE intermediate

    def __init__(
        self,
        unet: UNet2DConditionModel,
        text: torch.Tensor,
        timesteps: Sequence[float],
        labels: torch.Tensor | None = None,
        *,
        reuse_resnet_activation: bool = False,
    ) -> None:
        """`timesteps`: the UNet's timesteps (diffusion steps, or flow-matching times in [0, 1]).

        `labels`: the `[1, class_embed]` class labels of a UNet with a class embedding (constant).
        """
        self.unet = unet
        self.reuse_resnet_activation = reuse_resnet_activation
        self.up_weights: dict[torch.nn.Conv2d, torch.Tensor] = {}
        self.kv: dict[BasicTransformerBlock, tuple[torch.Tensor, torch.Tensor]] = {}
        self.qkv: dict[BasicTransformerBlock, torch.Tensor] = {}
        self.gemm = vit_gemm.load(text.device) if text.dtype == torch.float16 and text.is_cuda else None
        for m in unet.modules():
            if isinstance(m, BasicTransformerBlock):
                a = m.attn2
                k = a.to_k(text).view(1, text.shape[1], a.heads, -1).transpose(1, 2)
                v = a.to_v(text).view(1, text.shape[1], a.heads, -1).transpose(1, 2)
                self.kv[m] = (k, v)
                if self.gemm is not None:
                    self.qkv[m] = _pack(m)
        resnets = [m for m in unet.modules() if isinstance(m, ResnetBlock2D) and m.time_emb_proj is not None]
        self.temb: dict[float, dict[ResnetBlock2D, torch.Tensor]] = {}
        for t in timesteps:
            tf = timestep_features(torch.tensor([t], device=text.device), unet.conv_in.out_channels).to(text.dtype)
            e = unet.time_embedding(tf)
            if unet.class_embedding is not None:
                e = e + unet.class_embedding(labels.to(text.dtype))
            e = F.silu(e)
            self.temb[t] = {r: r.conv1.bias + r.time_emb_proj(e)[0] for r in resnets}  # conv1 bias + projection

    def release_constant_projections(self) -> None:
        """Drop weights used only to compute the fixed prompt and timestep tables.

        Only for a kernels runner that owns this UNet exclusively. The original
        UNet forward can no longer be used after the projections are removed.
        """
        for block in self.kv:
            del block.attn2.to_k, block.attn2.to_v
        for r in next(iter(self.temb.values())):
            r.time_emb_proj = None
        del self.unet.time_embedding
        self.unet.class_embedding = None

    def conv(self, x: torch.Tensor, c: torch.nn.Conv2d, bias: torch.Tensor | None = None) -> torch.Tensor:
        """A 2-D conv as a cuDNN fp16-accumulate graph (bias, default `c.bias`, in the same plan), channels-last out."""
        return cudnn_hacc.conv_half_acc(
            x,
            c.weight,
            c.bias if bias is None else bias,
            list(c.padding),
            list(c.stride),
            list(c.dilation),
            fuse_bias=True,
        )

    def linear(
        self, x: torch.Tensor, lin: torch.nn.Linear, res: torch.Tensor | None = None, *, inplace: bool = False
    ) -> torch.Tensor:
        """`lin(x) (+ res)`: one fp16-accumulate `vit_gemm` (into `res` with `inplace`), else torch."""
        if self.gemm is None:
            y = lin(x)
            return y if res is None else (res.add_(y) if inplace else y.add_(res))
        return self.gemm.gemm(x, lin.weight, lin.bias, res=res, out=res if inplace else None)

    def _vae_rows(self, x: torch.Tensor, channels: int) -> int:
        """Return the stripe height when three or more stripes are needed."""
        budget = self.vae_tile_bytes
        b, _, h, w = x.shape
        row_bytes = b * w * channels * x.element_size()
        return max(1, budget // row_bytes) if budget and h * row_bytes >= 3 * budget else 0

    def _vae_norm_conv(  # noqa: PLR0913 - the band's convolution and optional residual
        self,
        x: torch.Tensor,
        gn: torch.nn.GroupNorm,
        conv: torch.nn.Conv2d,
        rows: int,
        *,
        skip: torch.Tensor | None = None,
        shortcut: torch.nn.Conv2d | None = None,
    ) -> torch.Tensor:
        """Apply norm, activation and convolution by row bands using the full-image stats."""
        b, _, height, width = x.shape
        scale, shift = _group_affine(x, gn)
        halo = conv.kernel_size[0] // 2
        out = skip if shortcut is None else None
        for start in range(0, height, rows):
            end = min(start + rows, height)
            lo, hi = max(0, start - halo), min(height, end + halo)
            stripe = x[..., lo:hi, :]
            part = _affine_silu(stripe, scale, shift, fused=self.fuse_affine_silu)
            tile = self.conv(part, conv)
            tile = tile[..., start - lo : end - lo, :]
            del part
            if out is None:
                out = torch.empty(
                    (b, tile.shape[1], height, width),
                    dtype=tile.dtype,
                    device=tile.device,
                    memory_format=torch.channels_last,
                )
            if skip is None:
                out[..., start:end, :].copy_(tile)
            else:  # the residual add stores into the band (in place into `skip` without a shortcut)
                skip_part = skip[..., start:end, :]
                res = skip_part if shortcut is None else self.conv(skip_part, shortcut)
                torch.add(tile, res, out=out[..., start:end, :])
                del res
            del tile
        assert out is not None  # noqa: S101 - the feature map has at least one row
        return out

    def _vae_resnet(self, r: ResnetBlock2D, x: torch.Tensor) -> torch.Tensor:
        rows = self._vae_rows(x, max(r.conv1.in_channels, r.conv1.out_channels))
        if not rows:
            return self.resnet(r, x, None)
        h = self._vae_norm_conv(x, r.norm1, r.conv1, rows)
        return self._vae_norm_conv(h, r.norm2, r.conv2, rows, skip=x, shortcut=r.conv_shortcut)

    def upconv(self, x: torch.Tensor, c: torch.nn.Conv2d) -> torch.Tensor:
        """`c(nearest_2x(x))` as one fp16-accumulate transposed conv (`shared.up_deconv`).

        4 instead of 9 multiply-adds per output pixel and no upsampled input map.
        """
        w = self.up_weights.get(c)
        if w is None:
            w = self.up_weights[c] = up_deconv_weight(c.weight).contiguous(memory_format=torch.channels_last)
        y = cudnn_hacc.deconv_half_acc(x, w, (1, 1), (2, 2))
        return y if c.bias is None else y.add_(c.bias.view(1, -1, 1, 1))

    def resnet(self, r: ResnetBlock2D, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        """`ResnetBlock2D.forward`; `bias`: conv1's bias plus the time-embedding projection (`self.temb`)."""
        h = self.conv(group_norm(x, r.norm1, silu=True, fused=self.fuse_affine_silu), r.conv1, bias)
        if self.reuse_resnet_activation:
            scale, shift = _group_affine(h, r.norm2)
            h = _affine_silu(h, scale, shift, fused=self.fuse_affine_silu, inplace=True)
        else:
            h = group_norm(h, r.norm2, silu=True, fused=self.fuse_affine_silu)
        h = self.conv(h, r.conv2)
        if r.conv_shortcut is not None:
            x = self.conv(x, r.conv_shortcut)
        return h.add_(x)

    def self_attention(self, blk: BasicTransformerBlock, x: torch.Tensor) -> torch.Tensor:
        """The attention part of `blk.attn1(x)` (without `to_out`) as `[B, N, C]`.

        Packed q | k | v GEMM; long fp16 head-dim-40/64/80 sequences use the fp16-accumulate flash kernel.
        """
        a = blk.attn1
        b, n, c = x.shape
        if self.gemm is None:
            q, k, v = (lin(x).view(b, n, a.heads, -1).transpose(1, 2) for lin in (a.to_q, a.to_k, a.to_v))
        else:
            qkv = self.gemm.gemm(x, self.qkv[blk]).view(b, n, 3, a.heads, -1)
            q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
        flash = n >= FLASH_MIN_TOKENS and c // a.heads in flash_hacc.NATIVE_DIMS and x.dtype == torch.float16
        o = flash_hacc.attention(q, k, v) if flash else F.scaled_dot_product_attention(q, k, v)
        return o.transpose(1, 2).reshape(b, n, c)

    def transformer(self, m: Transformer2DModel, x: torch.Tensor) -> torch.Tensor:
        """`Transformer2DModel.forward` on a channels-last map (the token views need no copies)."""
        b, c, h, w = x.shape
        tokens = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        t = self.linear(group_norm(x, m.norm).permute(0, 2, 3, 1).reshape(b, h * w, c), m.proj_in)
        blk = m.transformer_blocks[0]
        t = self.linear(self.self_attention(blk, blk.norm1(t)), blk.attn1.to_out[0], t, inplace=True)
        a = blk.attn2
        q = self.linear(blk.norm2(t), a.to_q).view(b, h * w, a.heads, -1).transpose(1, 2)
        k, v = self.kv[blk]
        o = F.scaled_dot_product_attention(q, k.expand(b, -1, -1, -1), v.expand(b, -1, -1, -1))
        t = self.linear(o.transpose(1, 2).reshape(b, h * w, c), a.to_out[0], t, inplace=True)
        out = blk.ff.net[2]
        if self.gemm is None:
            g = blk.ff.net[0](blk.norm3(t))
        else:
            p = blk.ff.net[0].proj
            g = self.gemm.gemm(blk.norm3(t), p.weight, p.bias, geglu=True)
        t = self.linear(g, out, t, inplace=True)
        return self.linear(t, m.proj_out, tokens).view(b, h, w, c).permute(0, 3, 1, 2)

    def down(self, blk: DownBlock, x: torch.Tensor, temb: dict) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """`DownBlock.forward`."""
        skips = []
        for i, r in enumerate(blk.resnets):
            x = self.resnet(r, x, temb[r])
            if hasattr(blk, "attentions"):
                x = self.transformer(blk.attentions[i], x)
            skips.append(x)
        if blk.downsamplers is not None:
            x = self.conv(x, blk.downsamplers[0].conv)
            skips.append(x)
        return x, skips

    def up(
        self, blk: UpBlock, x: torch.Tensor, skips: list[torch.Tensor], temb: dict, size: tuple | None
    ) -> torch.Tensor:
        """`UpBlock.forward`."""
        for i, r in enumerate(blk.resnets):
            x = self.resnet(r, torch.cat([x, skips.pop()], dim=1), temb[r])
            if hasattr(blk, "attentions"):
                x = self.transformer(blk.attentions[i], x)
        if blk.upsamplers is not None:
            if size is None:
                x = self.upconv(x, blk.upsamplers[0].conv)
            else:
                x = self.conv(F.interpolate(x, size=size, mode="nearest"), blk.upsamplers[0].conv)
        return x

    def mid(self, blk: MidBlock, x: torch.Tensor, temb: dict) -> torch.Tensor:
        """`MidBlock.forward`."""
        x = self.resnet(blk.resnets[0], x, temb[blk.resnets[0]])
        x = self.transformer(blk.attentions[0], x)
        return self.resnet(blk.resnets[1], x, temb[blk.resnets[1]])

    def encode(self, x: torch.Tensor, t: float) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """`UNet2DConditionModel.encode` (mid output, skips) for one of the load-time timesteps."""
        u, temb = self.unet, self.temb[t]
        x = self.conv(x.contiguous(memory_format=torch.channels_last), u.conv_in)
        skips = [x]
        for blk in u.down_blocks:
            x, s = self.down(blk, x, temb)
            skips += s
        return self.mid(u.mid_block, x, temb), skips

    def unet_forward(
        self, x: torch.Tensor, t: float, residuals: tuple[list[torch.Tensor], torch.Tensor] | None = None
    ) -> torch.Tensor:
        """`UNet2DConditionModel.forward(x, t, empty prompt, residuals=...)` for one of the load-time timesteps."""
        u, temb = self.unet, self.temb[t]
        odd = any(s % 2 ** (len(u.up_blocks) - 1) for s in x.shape[-2:])
        x, skips = self.encode(x, t)
        if residuals is not None:
            skips = [s.add_(r) for s, r in zip(skips, residuals[0], strict=True)]
            x = x.add_(residuals[1])
        for blk in u.up_blocks:
            mine = skips[-len(blk.resnets) :]
            del skips[-len(blk.resnets) :]
            size = tuple(skips[-1].shape[2:]) if odd and blk.upsamplers is not None else None
            x = self.up(blk, x, mine, temb, size)
        return self.conv(group_norm(x, u.conv_norm_out, silu=True, fused=self.fuse_affine_silu), u.conv_out)

    def control(self, x: torch.Tensor, t: float) -> tuple[list[torch.Tensor], torch.Tensor]:
        """`ControlNetEncoder.forward` (this `Fast` holds the ControlNet as `unet`)."""
        x, skips = self.encode(x, t)
        return skips, x

    def vae_attention(self, m: AttentionBlock, x: torch.Tensor) -> torch.Tensor:
        """`vae.AttentionBlock.forward` on a channels-last map."""
        b, c, h, w = x.shape
        t = group_norm(x, m.group_norm).permute(0, 2, 3, 1).reshape(b, h * w, c)
        q, k, v = (lin(t)[:, None] for lin in (m.query, m.key, m.value))
        o = (
            _long_attention(q[:, 0], k[:, 0], v[:, 0])
            if h * w > FLASH_MIN_TOKENS
            else F.scaled_dot_product_attention(q, k, v)[:, 0]
        )
        return m.proj_attn(o).view(b, h, w, c).permute(0, 3, 1, 2).add_(x)

    def vae_mid(self, m: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        """`vae.MidBlock.forward`."""
        x = self.resnet(m.resnets[0], x, None)
        x = self.vae_attention(m.attentions[0], x)
        return self.resnet(m.resnets[1], x, None)

    def encode_mean(self, vae: AutoencoderKL, x: torch.Tensor) -> torch.Tensor:
        """`AutoencoderKL.encode_mean`."""
        return self.encode_moments(vae, x).chunk(2, dim=1)[0]

    def encode_moments(self, vae: AutoencoderKL, x: torch.Tensor) -> torch.Tensor:
        """`AutoencoderKL.encode_moments`."""
        e = vae.encoder
        x = self.conv(x.contiguous(memory_format=torch.channels_last), e.conv_in)
        for blk in e.down_blocks:
            for r in blk.resnets:  # ty: ignore[not-iterable] - ModuleList
                x = self._vae_resnet(r, x)
            if blk.downsamplers is not None:
                x = self.conv(F.pad(x, (0, 1, 0, 1)), blk.downsamplers[0].conv)
        x = self.vae_mid(e.mid_block, x)
        x = self.conv(group_norm(x, e.conv_norm_out, silu=True, fused=self.fuse_affine_silu), e.conv_out)
        return self.conv(x, vae.quant_conv)

    def decode(self, vae: AutoencoderKL, z: torch.Tensor) -> torch.Tensor:
        """`AutoencoderKL.decode`."""
        d = vae.decoder
        x = self.conv(self.conv(z.contiguous(memory_format=torch.channels_last), vae.post_quant_conv), d.conv_in)
        x = self.vae_mid(d.mid_block, x)
        for blk in d.up_blocks:
            for r in blk.resnets:  # ty: ignore[not-iterable] - ModuleList
                x = self._vae_resnet(r, x)
            if blk.upsamplers is not None:
                x = self.upconv(x, blk.upsamplers[0].conv)
        rows = self._vae_rows(x, x.shape[1])
        if rows:
            return self._vae_norm_conv(x, d.conv_norm_out, d.conv_out, rows)
        return self.conv(group_norm(x, d.conv_norm_out, silu=True, fused=self.fuse_affine_silu), d.conv_out)
