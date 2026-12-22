"""Kernels-mode pieces of the DPT-BEiT-L shared by MiDaS and ZoeDepth.

fp16 BEiT tokens (fused GEMMs, flash attention that looks the relative position bias up) and the DPT reassemble / fusion
decoder on cuDNN fp16-accumulate convs (channels-last), returning the decoder features both families read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks._core.half import fp16_accumulate
from fastforks._core.patch import override
from fastforks.kernels import bilinear_cl, cudnn_hacc, dpt_fused, flash_hacc

from ._torch import rel_pos_table

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .net.beit import Block
    from .net.dpt import DPTDepthModel

__all__ = ["conv", "decoder", "encode", "fp16_accumulate", "to_kernels"]


def conv(x: torch.Tensor, c: Any) -> torch.Tensor:  # noqa: ANN401 - a vendored Conv2d / ConvTranspose2d
    """fp16 channels-last cuDNN conv or transposed conv with fp16 accumulation."""
    if isinstance(c, torch.nn.ConvTranspose2d):
        return cudnn_hacc.module_deconv(c, x)
    return cudnn_hacc.module_conv(c, x)


def decoder(net: DPTDepthModel, layers: Sequence[torch.Tensor], h: int, w: int) -> list[torch.Tensor]:
    """Upstream reassemble + DPT fusion on fp16 tokens with cuDNN fp16-accumulate convs, channels-last.

    Returns `[out_conv, layer4_rn, path_4, path_3, path_2, path_1]` (ZoeDepth's feature hooks; `out_conv` is the
    32-channel ReLU output before the last 1x1 conv).
    """
    pre, s = net.pretrained, net.scratch
    gh, gw = h // 16, w // 16
    feats = []
    for i, t in enumerate(layers):
        post = getattr(pre, f"act_postprocess{i + 1}")
        x = post[0](t)  # project readout: Linear(cat(tokens, cls)) + GELU
        x = x.view(x.shape[0], gh, gw, -1).permute(0, 3, 1, 2)  # channels-last view
        for c in post[3:]:
            x = conv(x, c)
        feats.append(x)
    rn = [conv(f, getattr(s, f"layer{i + 1}_rn")) for i, f in enumerate(feats)]

    def rcu(r: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - vendored ResidualConvUnit_custom
        return conv(F.relu(conv(F.relu(x), r.conv1)), r.conv2).add_(x)

    def fuse(f: Any, x: torch.Tensor, skip: torch.Tensor | None, size: Sequence[int] | None) -> torch.Tensor:  # noqa: ANN401 - vendored FeatureFusionBlock_custom
        if skip is not None:
            x = x + rcu(f.resConfUnit1, skip)
        x = rcu(f.resConfUnit2, x)
        if size is None:
            size = (x.shape[2] * 2, x.shape[3] * 2)
        x = bilinear_cl.interpolate(x, size, mode="bilinear", align_corners=True)
        return conv(x, f.out_conv)

    p4 = fuse(s.refinenet4, rn[3], None, rn[2].shape[2:])
    p3 = fuse(s.refinenet3, p4, rn[2], rn[1].shape[2:])
    p2 = fuse(s.refinenet2, p3, rn[1], rn[0].shape[2:])
    p1 = fuse(s.refinenet1, p2, rn[0], None)
    oc = s.output_conv
    y = conv(p1, oc[0])
    y = bilinear_cl.interpolate(y, (y.shape[2] * 2, y.shape[3] * 2), mode="bilinear", align_corners=True)
    y = F.relu_(conv(y, oc[2]))
    return [y, rn[3], p4, p3, p2, p1]


class _FusedBlock:
    """`Block.forward` on fused GEMMs: bias, GELU and `gamma * (.) + residual` in the epilogue, fp16 accumulation."""

    def __init__(self, blk: Block, dpt: dpt_fused.DptFused) -> None:
        """Take what `net.half()` would round: the LayerScale factors stay float32."""
        a = blk.attn
        self.dpt = dpt
        self.scales = blk.gamma_1.detach().clone(), blk.gamma_2.detach().clone()
        self.qkv_bias = torch.cat((a.q_bias, cast("torch.Tensor", a.k_bias), a.v_bias)).detach().half()
        self.table: tuple[tuple[int, int], torch.Tensor] | None = None

    def __call__(self, blk: Block, x: torch.Tensor, resolution: Sequence[int]) -> torch.Tensor:
        """The block's tokens for an image of `resolution` (h, w)."""
        a, m, linear = blk.attn, blk.mlp, self.dpt.gemm
        b, n, c = x.shape
        window = (int(resolution[0]) // 16, int(resolution[1]) // 16)
        if self.table is None or self.table[0] != window:  # one window per block, 12 KB per head at 512 x 768
            self.table = (window, rel_pos_table(a, window).contiguous())
        qkv = linear(blk.norm1(x), a.qkv.weight, self.qkv_bias).view(b, n, 3, a.num_heads, -1)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
        o = flash_hacc.attention_table(q, k, v, self.table[1], window[1]).transpose(1, 2).reshape(b, n, c)
        del qkv, q, k, v
        x = linear(o, a.proj.weight, a.proj.bias, scale=self.scales[0], res=x)
        hidden = linear(blk.norm2(x), m.fc1.weight, m.fc1.bias, act=self.dpt.gelu)
        return linear(hidden, m.fc2.weight, m.fc2.bias, scale=self.scales[1], res=x, out=x)


def _fused_forward(blk: Any, x: torch.Tensor, resolution: Sequence[int]) -> torch.Tensor:  # noqa: ANN401 - a Block
    return blk._ff_fused(blk, x, resolution)  # noqa: SLF001 - set by `to_kernels`


def to_kernels(net: DPTDepthModel) -> None:
    """fp16 weights, channels-last conv weights, fused BEiT blocks (in place).

    Loads `bilinear_cl`, `cudnn_hacc`, `dpt_fused` and `flash_hacc` for the device of `net`.
    """
    device = net.pretrained.model.cls_token.device
    for lib in (bilinear_cl, cudnn_hacc, flash_hacc):
        lib.load(device)
    dpt = dpt_fused.load(device)
    blocks: Any = net.pretrained.model.blocks
    for blk in blocks:
        blk._ff_fused = _FusedBlock(blk, dpt)  # noqa: SLF001 - our own attribute on the vendored block
        override(blk, _fused_forward)
    net.half()
    for m in net.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)


def encode(net: DPTDepthModel, x: torch.Tensor) -> list[torch.Tensor]:
    """fp16 BEiT tokens of the hooked blocks, fp16-accumulating GEMMs."""
    with fp16_accumulate():
        return net.pretrained.model.forward_features(x.half(), net.pretrained.hooks)
