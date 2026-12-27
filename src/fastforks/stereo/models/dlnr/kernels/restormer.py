"""Kernels Restormer TransformerBlock of DLNR's extractor (port of our `fastbb.restormer` kernel path).

The portable block (`net/extractor.py` `TransformerBlock.forward`, NHWC) with its non-GEMM work on `fastbb` kernels:
  - both LayerNorms as `torch_ln.norm_rows` (one read, one write, fp32 statistics)
  - the cosine scores of a head up to 96 channels wide in one read of the tokens (`channel_attn`); wider: q / k L2
    norms over the pixels as fp32 vector norms and q^T k as a chunked batched GEMM with fp32 output, the norms divided
    out of the [c, c] logits afterwards (same maths as normalising q and k first; no normalised copies)
  - the GDFN's depthwise 3x3 + GELU gate as one `dwgate` kernel; its hidden width padded to a multiple of 8 with
    zero weights (layout [a | 0 | b | 0]; padded channels are gelu(0) * 0 = 0) so that all GEMMs and loads are aligned
The token GEMMs are fused ones, attn @ v + project_out with the residual as one of them; q^T k stays cuBLAS with fp32
sums. `extract`: the extractor's forward, its pixel (un)shuffles and joins as one copy each.
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.layout import pixel_unshuffle
from fastforks._optimize.conv_ops import copy_into, dwconv, lin, linear, rsc
from fastforks.kernels import channel_attn, fastbb, torch_ln

from ..net.extractor import TransformerBlock, WithBias_LayerNorm

CHUNK = 1024  # rows per q^T k partial GEMM (one long-K GEMM per sample leaves the GPU mostly idle)


def _w2(conv: nn.Conv2d) -> torch.Tensor:
    return conv.weight.reshape(conv.out_channels, -1)


def _pad(t: torch.Tensor, h: int, hp: int) -> torch.Tensor:
    """[2h, ...] -> [2hp, ...] as [a | 0 | b | 0]."""
    z = t.new_zeros((hp - h, *t.shape[1:]))
    return torch.cat([t[:h], z, t[h:], z]).contiguous()


def _gram(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """q^T k over the rows of [B, HW, C] views -> [B, C, C] fp32."""
    b, hw, c = q.shape
    s = hw // CHUNK
    r0 = s * CHUNK if s > 1 else 0
    out = []
    for i in range(b):
        qb, kb = q[i], k[i]
        if r0 < hw:
            g = torch.mm(qb[r0:].t(), kb[r0:], out_dtype=torch.float32)
        else:
            g = q.new_zeros((c, c), dtype=torch.float32)
        if s > 1:
            qs, ks = qb[:r0].unflatten(0, (s, CHUNK)), kb[:r0].unflatten(0, (s, CHUNK))
            g = g + torch.bmm(qs.transpose(1, 2), ks, out_dtype=torch.float32).sum(0)
        out.append(g)
    return torch.stack(out)


class KernelsTransformerBlock(nn.Module):
    """Built from a float16 TransformerBlock (after `model.half()`; the fp32 parameters derived here stay fp32)."""

    ln1w: torch.Tensor
    ln2w: torch.Tensor
    wqkv: torch.Tensor
    wdw: torch.Tensor
    wp_t: torch.Tensor
    temp: torch.Tensor
    win: torch.Tensor
    wg: torch.Tensor
    wout: torch.Tensor
    ln1b: torch.Tensor | None
    ln2b: torch.Tensor | None
    bqkv: torch.Tensor | None
    bdw: torch.Tensor | None
    bp: torch.Tensor | None
    bin: torch.Tensor | None
    bg: torch.Tensor | None
    bout: torch.Tensor | None

    def __init__(self, blk: TransformerBlock) -> None:
        super().__init__()
        at, ff = blk.attn, blk.ffn
        c = at.project_out.out_channels
        if c % 8 or c > torch_ln.MAX_CHANNELS or blk.norm1.body.weight.dtype != torch.float16:
            msg = f"DLNR kernels Restormer: float16 blocks with C % 8 == 0, C <= {torch_ln.MAX_CHANNELS} only, got C = {c}"
            raise BackendUnavailableError(msg)
        self.heads = at.num_heads
        buf = lambda n, t: self.register_buffer(n, None if t is None else t.contiguous(), persistent=False)
        for i, nm in ((1, blk.norm1), (2, blk.norm2)):
            body = nm.body
            buf(f"ln{i}w", body.weight)
            buf(f"ln{i}b", body.bias if isinstance(body, WithBias_LayerNorm) else None)
        self.bias_free = not isinstance(blk.norm1.body, WithBias_LayerNorm)
        buf("wqkv", _w2(at.qkv))
        buf("bqkv", at.qkv.bias)
        buf("wdw", rsc(at.qkv_dwconv.weight))
        buf("bdw", at.qkv_dwconv.bias)
        buf("wp_t", _w2(at.project_out).t().float().reshape(self.heads, c // self.heads, c))  # [heads, c, C]
        buf("bp", at.project_out.bias)
        buf("temp", at.temperature.float().reshape(1, self.heads, 1, 1))
        win = _w2(ff.project_in)
        h = win.shape[0] // 2
        hp = (h + 7) // 8 * 8
        buf("win", _pad(win, h, hp))
        buf("bin", None if ff.project_in.bias is None else _pad(ff.project_in.bias, h, hp))
        buf("wg", _pad(_w2(ff.dwconv).float(), h, hp).t())  # [9, 2hp]
        buf("bg", None if ff.dwconv.bias is None else _pad(ff.dwconv.bias.float(), h, hp))
        wout = _w2(ff.project_out)  # [C, h]
        buf("wout", F.pad(wout, (0, hp - h)).contiguous())  # [C, hp]
        buf("bout", ff.project_out.bias)

    def _scores(self, t: torch.Tensor) -> torch.Tensor:
        """`normalize(q) normalize(k)^T` per head, over the pixels of the tokens [q | k | v]: fp32 [B, heads, c, c]."""
        heads, c = self.heads, t.shape[2] // 3
        if channel_attn.fits(t, heads):
            return channel_attn.scores(t, heads)
        b, cc = t.shape[0], c // heads
        nrm = torch.linalg.vector_norm(t[:, :, : 2 * c], dim=1, dtype=torch.float32).clamp_(min=1e-12)  # [B, 2C]
        g = _gram(t[:, :, :c], t[:, :, c : 2 * c])  # [B, C, C]
        g = torch.diagonal(g.view(b, heads, cc, heads, cc), dim1=1, dim2=3).permute(0, 3, 1, 2)  # [B, heads, c, c]
        return g / (nrm[:, :c].reshape(b, heads, cc, 1) * nrm[:, c:].reshape(b, heads, 1, cc))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, C, H, W] float16 (channels-last) -> channels-last NCHW view."""
        b, c, hh, ww = x.shape
        xh = x.permute(0, 2, 3, 1).contiguous()  # free for channels-last input
        x3 = xh.reshape(b, hh * ww, c)

        # MDTA
        y = torch_ln.norm_rows(xh, self.ln1w, self.ln1b, 1e-5, bias_free=self.bias_free)
        t = dwconv(linear(y, self.wqkv, self.bqkv).permute(0, 3, 1, 2), self.wdw, self.bdw, padding=(1, 1))
        t = t.permute(0, 2, 3, 1).reshape(b, hh * ww, 3 * c)
        attn = torch.softmax(self._scores(t) * self.temp, dim=-1)
        m = torch.matmul(attn.transpose(-1, -2), self.wp_t).reshape(b, c, c).mT.to(x.dtype).contiguous()
        x3 = torch.stack([lin(v, w, self.bp, r) for v, w, r in zip(t[:, :, 2 * c :], m, x3, strict=True)])

        # GDFN
        y = torch_ln.norm_rows(x3.reshape(b, hh, ww, c), self.ln2w, self.ln2b, 1e-5, bias_free=self.bias_free)
        gg = fastbb.dwgate(linear(y, self.win, self.bin), self.wg, self.bg)  # [B, H, W, hp]
        return lin(gg, self.wout, self.bout, res=x3).permute(0, 3, 1, 2)


def swap_blocks(mod: nn.Module) -> int:
    """Replace every TransformerBlock below `mod` by a KernelsTransformerBlock; returns the count."""
    n = 0
    for name, ch in mod.named_children():
        if isinstance(ch, TransformerBlock):
            setattr(mod, name, KernelsTransformerBlock(ch))
            n += 1
        else:
            n += swap_blocks(ch)
    return n


def _down(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """`Downsample.forward`."""
    return pixel_unshuffle(m.body[0](x), 2)


def _up(m: nn.Module, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    """`cat((Upsample.forward(x), skip), 1)`: the shuffle straight into the joined map."""
    y, (b, c, h, w) = m.body[0](x), skip.shape
    out = torch.empty((b, 2 * c, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    rows = y.permute(0, 2, 3, 1).view(b, h // 2, w // 2, c, 2, 2).permute(0, 1, 4, 2, 5, 3)
    out.permute(0, 2, 3, 1).view(b, h // 2, 2, w // 2, 2, 2 * c)[..., :c].copy_(rows)
    copy_into(out[:, c:], skip)
    return out


def extract(m: Any, left: torch.Tensor, right: torch.Tensor) -> tuple[Any, ...]:  # noqa: ANN401 - a torch module
    """`Channel_Attention_Transformer_Extractor.forward` of a pair of fp32 images, fp16 channels-last throughout."""
    _, c, h, w = left.shape
    x = torch.empty(
        (2, 16 * c, h // 4, w // 4), device=left.device, dtype=torch.float16, memory_format=torch.channels_last
    )
    for to, image in zip(x.permute(0, 2, 3, 1).view(2, h // 4, w // 4, c, 4, 4), (left, right), strict=True):
        to.copy_(image.view(c, h // 4, 4, w // 4, 4).permute(1, 3, 0, 2, 4))
    skip1 = m.encoder_level1(m.patch_embed(x))
    skip2 = m.encoder_level2(_down(m.down1_2, skip1))
    skip3 = m.encoder_level3(_down(m.down2_3, skip2))
    x = m.reduce_chan_level3(_up(m.up4_3, m.latent(_down(m.down3_4, skip3)), skip3))
    del skip3
    out16 = [m.output16(x[:1])] * 2
    x = _up(m.up3_2, m.decoder_level3(x), skip2)
    del skip2
    out08 = [f(x[:1]) for f in m.outputs08]
    x = _up(m.up2_1, m.decoder_level2(m.reduce_chan_level2(x)), skip1)
    del skip1
    return [f(x[:1]) for f in m.outputs04], out08, out16, x
