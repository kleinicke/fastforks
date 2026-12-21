"""Sapiens2 fp16 kernels.

The attention input (q / k RMSNorm, RoPE, repeated key / value heads) and the decoder's InstanceNorm + SiLU, with the
roundings of the portable path. `FastBlocks` runs the block GEMMs on `vit_gemm` (fp16 accumulation, the residual,
LayerScale and SwiGLU in the GEMM epilogues) and the attention on fastbb `Flash64`.
"""

from pathlib import Path
from typing import Any

import torch
from torch import nn

from fastforks._core.kernels import CubinModule, cubin_library, half_rate_fp32_acc, linear
from fastforks.kernels import cudnn_hacc, vit_gemm
from fastforks.kernels.fastbb import Flash64

SIGNATURES = {
    "qkv_prep": "ppppppppiiiifl",
    "inorm_stats": "ppiii",
    "inorm_finalize": "pppiiifi",
    "inorm_apply": "ppiil",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

HEAD_DIM = 64
_SPLITS = 64  # pixel slices of the InstanceNorm statistics
_ROWS = 8  # pixel rows per block of the statistics


def qkv_prep(  # noqa: PLR0913, PLR0917 - the kernel's arguments
    lib: CubinModule,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    heads: int,
    kv: int,
    extra: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalise and rotate the packed `[B, N, (heads + 2 kv) 64]` projection: q, k, v as `[B, heads, N, 64]` views."""
    b, n, width = qkv.shape
    if width != (heads + 2 * kv) * HEAD_DIM or heads % kv or not qkv.is_contiguous():
        msg = f"qkv_prep: {tuple(qkv.shape)} does not match {heads} heads and {kv} key / value heads of {HEAD_DIM}"
        raise ValueError(msg)
    q, k, v = (torch.empty(b, n, heads, HEAD_DIM, dtype=qkv.dtype, device=qkv.device) for _ in range(3))
    total = b * n * heads
    grid, block = linear(total * 32)
    lib.launch("qkv_prep", grid, block, qkv, q_weight, k_weight, sin, cos, q, k, v, n, heads, kv, extra, eps, total)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def inorm_silu_(lib: CubinModule, x: torch.Tensor, eps: float) -> torch.Tensor:
    """InstanceNorm (no affine) + SiLU of a channels-last fp16 `[B, C, H, W]` map, in place."""
    b, c, h, w = x.shape
    if c % 2 or not x.is_contiguous(memory_format=torch.channels_last):
        msg = "inorm_silu_: expects a channels-last fp16 map with an even number of channels"
        raise ValueError(msg)
    part = torch.empty(b, _SPLITS, c, 2, dtype=torch.float32, device=x.device)
    ab = torch.empty(b, c, 2, dtype=torch.float32, device=x.device)
    lib.launch("inorm_stats", (-(-c // 32), b, _SPLITS), (32, _ROWS, 1), x, part, h * w, c, _SPLITS)
    grid, block = linear(b * c)
    lib.launch("inorm_finalize", grid, block, x, part, ab, h * w, c, _SPLITS, eps, b * c)
    grid, block = linear(x.numel() // 2)
    lib.launch("inorm_apply", grid, block, x, ab, h * w, c, x.numel() // 2)
    return x


class FastBlocks:
    """The fused fp16 transformer block and decoder normalisation of the Sapiens2 families (any `Backbone`).

    Packs each block's q / k / v projections into one matrix (the originals become views of it), so one GEMM
    produces all three, and reorders the SwiGLU gate / up rows in place for the `vit_gemm` epilogue (the block's own
    `ffn.forward` is not usable afterwards); `block` is `Layer.forward` with the fused steps and `norm_act` is
    InstanceNorm + SiLU; `deconv` / `conv` run the decoder convolutions with fp16 accumulation on GeForce cards
    (cuDNN, twice the fp32-accumulate rate there; each is followed by an InstanceNorm).
    """

    def __init__(
        self,
        device: torch.device,
        blocks: nn.ModuleList,
        rope: tuple[torch.Tensor, torch.Tensor],
        extra: int,
        eps: float,
    ) -> None:
        """Load the kernels and pack the projections of `blocks` (their weights must be fp16 on `device`)."""
        self.ops, self.vit, self.flash = load(device), vit_gemm.load(device), Flash64("hh")
        self.sin, self.cos = (t.contiguous() for t in rope)
        self.extra, self.eps = extra, eps
        self.hacc = half_rate_fp32_acc(device)
        for layer in blocks:
            a: Any = layer.attn
            if a.wq.weight.shape[0] // a.heads != HEAD_DIM:
                msg = f"the Sapiens2 kernels need a head dimension of {HEAD_DIM}, not {a.wq.weight.shape[0] // a.heads}"
                raise ValueError(msg)
            parts = (a.wq, a.wk, a.wv)
            a.wqkv = torch.cat([m.weight for m in parts])
            a.bqkv = torch.cat([m.bias for m in parts])
            sizes = [m.out_features for m in parts]
            for m, w, bias in zip(parts, a.wqkv.split(sizes), a.bqkv.split(sizes), strict=True):
                m.weight = nn.Parameter(w, requires_grad=False)  # views of the packed matrix
                m.bias = nn.Parameter(bias, requires_grad=False)
            a.gamma32 = a.gamma.weight.float().contiguous()
            ffn: Any = layer.ffn
            w12 = ffn.w12
            w12.weight = nn.Parameter(vit_gemm.swiglu_rows(w12.weight), requires_grad=False)
            w12.bias = nn.Parameter(vit_gemm.swiglu_rows(w12.bias), requires_grad=False)

    def block(self, layer: Any, t: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `Layer` of any Sapiens2 `net`
        """`Layer.forward` of one block with the fused steps (`t` is not modified)."""
        a, f = layer.attn, layer.ffn
        b, n, c = t.shape
        qkv = self.vit.gemm(layer.ln1(t), a.wqkv, a.bqkv)
        q, k, v = qkv_prep(
            self.ops, qkv, a.q_norm.weight, a.k_norm.weight, self.sin, self.cos, a.heads, a.kv, self.extra, self.eps
        )
        del qkv
        o = self.flash(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), HEAD_DIM**-0.5).view(b, n, c)
        del q, k, v  # free attention scratch before the feed-forward expansion
        t = self.vit.gemm(o, a.proj.weight, a.proj.bias, scale=a.gamma32, res=t)
        del o
        hidden = self.vit.gemm(layer.ln2(t), f.w12.weight, f.w12.bias, swiglu=True)
        return self.vit.gemm(hidden, f.w3.weight, f.w3.bias, res=t, out=t)

    def norm_act(self, x: torch.Tensor, eps: float) -> torch.Tensor:
        """The decoder's InstanceNorm + SiLU of a channels-last map, in place."""
        return inorm_silu_(self.ops, x, eps)

    def deconv(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """The decoder's transposed convolution (stride 2, padding 1) of a channels-last map."""
        if self.hacc:
            return cudnn_hacc.deconv_half_acc(x, w, (1, 1), (2, 2))
        return torch.nn.functional.conv_transpose2d(x, w, None, 2, 1)

    def conv(self, x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, pad: int = 0) -> torch.Tensor:
        """A decoder convolution (stride 1) of a channels-last map."""
        if self.hacc:
            return cudnn_hacc.conv_half_acc(x, w, bias, (pad, pad), (1, 1))
        return torch.nn.functional.conv2d(x, w, bias, padding=pad)
