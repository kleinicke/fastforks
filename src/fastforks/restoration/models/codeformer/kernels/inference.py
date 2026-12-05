"""Kernels inference path for CodeFormer (general: any batch, the aligned 512 x 512 crop; no per-size compilation).

`prepare_kernels(net, device)` (fp32 network on `device`), then `forward_kernels(net, x, w)` (`x` in [-1, 1], fp16):
  - pure fp16 weights and NHWC activations; every convolution with multiple-of-8 input and output channels as one
    fvm_conv implicit GEMM with its bias (and residual) in the epilogue, the 3-channel first / last convs through
    `cnn_kernels.conv_ep` (fp16-accumulate cuDNN graphs)
  - the pre-activation `ResBlock`s as GroupNorm + SiLU, conv + bias, conv + bias + residual (the skip added in the
    epilogue)
  - the generator's `Upsample` (nearest 2x, 3x3 conv) as one sub-pixel 2x2 conv of the low-res map (the four output
    phases as 4C output channels; 16 instead of 36 C^2 MACs per input pixel) and one interleaving copy
  - the 16 x 16 transformer as in portable (one SDPA call per attention); logits head, code lookup and the adaptive
    instance normalisation of the quantised features in float32
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.patch import is_base, override
from fastforks._optimize.conv_ops import conv_fused
from fastforks.kernels import fvm_conv
from fastforks.kernels.group_silu import group_silu, group_stats
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import CL, conv_ep, epilogue

from ..net.codeformer_arch import calc_mean_std
from ..net.vqgan_arch import Downsample, ResBlock, Upsample

if TYPE_CHECKING:
    from ..net import CodeFormer


def _conv(m: nn.Conv2d, x: torch.Tensor, r: torch.Tensor | None = None) -> torch.Tensor:
    """conv + bias (+ `r`) of a prepared conv: fvm_conv when `prepare_kernels` marked it, else `conv_ep`."""
    if getattr(m, "_fvm", False):
        return conv_fused(x, m.weight, m.bias, r, m.padding, m.stride, 0)
    return conv_ep(m, x, r=r)


def _fvm_forward(self: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    return conv_fused(x, self.weight, self.bias, None, self.padding, self.stride, 0)


def _resblock_forward(self: ResBlock, x_in: torch.Tensor) -> torch.Tensor:
    """GroupNorm -> SiLU -> conv -> GroupNorm -> SiLU -> conv, + skip (1 x 1 conv or identity), the sum in the epilogue."""
    skip = x_in if self.in_channels == self.out_channels else _conv(self.conv_out, x_in)
    x = _conv(self.conv1, group_silu(self.norm1, x_in, inplace=False))
    return _conv(self.conv2, group_silu(self.norm2, x, inplace=True), skip.contiguous(memory_format=CL))


def _downsample_forward(self: Downsample, x: torch.Tensor) -> torch.Tensor:
    return _conv(self.conv, F.pad(x, (0, 1, 0, 1)).contiguous(memory_format=CL))


# The 3x3 kernel rows on each of the two input rows an output phase reads: a = 0 (even output rows) reads row i - 1 with
# kernel row 0 and row i with rows 1, 2; a = 1 reads row i with rows 0, 1 and row i + 1 with row 2. Columns likewise.
_PHASE_TAPS = ((1, 0, 0), (0, 1, 1)), ((1, 1, 0), (0, 0, 1))  # [a][tap][kernel row]


def _subpixel_weight(w: torch.Tensor) -> torch.Tensor:
    """3x3 conv weights [C', C, 3, 3] of a conv after a nearest 2x upsampling -> the 2x2 phase convs [4C', C, 2, 2].

    Output channels phase-major ((a, b) = (0, 0), (0, 1), (1, 0), (1, 1)); taps summed in float32, channels-last fp16.
    """
    m = torch.tensor(_PHASE_TAPS, dtype=torch.float32, device=w.device)
    w4 = torch.einsum("aur,bvs,ocrs->abocuv", m, m, w.float())
    return w4.reshape(-1, w.shape[1], 2, 2).half().contiguous(memory_format=CL)


def _upsample_forward(self: Upsample, x: torch.Tensor) -> torch.Tensor:
    """`conv3x3(nearest2x(x))`: output pixel (2i + a, 2j + b) is phase (a, b) of the 2x2 conv (padding 1) at (i + a, j + b)."""
    n, _, h, w = x.shape
    c = self._b4.shape[0] // 4
    y = conv_fused(x, self._w4, self._b4, None, (1, 1), (1, 1), 0)  # [n, 4c, h + 1, w + 1] channels-last
    s = y.stride()
    phases = y.as_strided((n, h, 2, w, 2, c), (s[0], s[2], s[2] + 2 * c, s[3], s[3] + c, 1))
    out = torch.empty((n, 2 * h, 2 * w, c), device=x.device, dtype=x.dtype)
    out.view(n, h, 2, w, 2, c).copy_(phases)
    return out.permute(0, 3, 1, 2)


def _groupnorm_forward(self: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    """GroupNorm of the generator's last block, in place on its channels-last map (torch's returns NCHW: a copy before the conv)."""
    if x.shape[0] != 1 or x.dtype != torch.float16 or not x.is_contiguous(memory_format=CL) or x.shape[1] % 8:
        return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
    st = group_stats(x, self.num_groups, self.eps)  # [groups, 2] (mean, rstd)
    w = x.shape[1] // self.num_groups
    rstd, mean = st[:, 1].repeat_interleave(w), st[:, 0].repeat_interleave(w)
    s = self.weight.float() * rstd
    return epilogue(x, s.contiguous(), (self.bias.float() - mean * s).contiguous())


def prepare_kernels(net: CodeFormer, device: torch.device) -> None:
    """Switch `net` (fp32, eval, on `device`) to the kernels path in place.

    Raises:
        KernelUnavailableError: A kernel library is unusable on `device`.
    """
    for m in net.modules():
        if isinstance(m, ResBlock):
            override(m, _resblock_forward)
        elif isinstance(m, Downsample):
            override(m, _downsample_forward)
        elif isinstance(m, Upsample) and m.conv.in_channels % 8 == 0 and m.conv.out_channels % 8 == 0:
            m._w4 = _subpixel_weight(m.conv.weight.detach())
            m._b4 = m.conv.bias.detach().half().repeat(4)
            m.conv = None  # its weights live on only as `_w4` (-7.7 MB resident)
            override(m, _upsample_forward)
    override(net.generator.blocks[-2], _groupnorm_forward)
    cnn_kernels.prepare_generic(net, device)
    fvm_conv.load(device)
    for m in net.modules():
        if (
            is_base(m, nn.Conv2d)
            and m.groups == 1
            and tuple(m.dilation) == (1, 1)
            and m.in_channels % 8 == 0
            and m.out_channels % 8 == 0  # no padded output channels
            and isinstance(m.padding, tuple)
            and m.padding_mode == "zeros"
        ):
            m._fvm = True
            override(m, _fvm_forward)


def _adain(content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    """`adaptive_instance_normalization` (float32 statistics) of two small channels-last maps."""
    content, style = content.float().contiguous(), style.float().contiguous()
    s_mean, s_std = calc_mean_std(style)
    c_mean, c_std = calc_mean_std(content)
    return ((content - c_mean) / c_std * s_std + s_mean).contiguous(memory_format=CL)


@torch.no_grad()
def forward_kernels(net: CodeFormer, x: torch.Tensor, w: float) -> torch.Tensor:
    """`CodeFormer.forward(x, w=w, adain=True)[0]` at inference; `x` fp16 [-1, 1]."""
    m: nn.Module = net
    x = x.contiguous(memory_format=CL)
    enc = {}
    taps = {m.fuse_encoder_block[s] for s in m.connect_list}
    for i, block in enumerate(m.encoder.blocks):
        x = block(x)
        if w > 0 and i in taps:
            enc[str(x.shape[-1])] = x
    lq = x
    b = x.shape[0]
    pos = m.position_emb.unsqueeze(1).expand(-1, b, -1)
    q = m.feat_emb(lq.flatten(2).permute(2, 0, 1))
    for layer in m.ft_layers:
        q = layer(q, query_pos=pos)
    ln, fc = m.idx_pred_layer
    logits = F.linear(
        F.layer_norm(q.float(), ln.normalized_shape, ln.weight.float(), ln.bias.float(), ln.eps), fc.weight.float()
    )
    idx = logits.argmax(dim=2).transpose(0, 1)
    quant = F.embedding(idx, m.quantize.embedding.weight).view(b, 16, 16, -1).permute(0, 3, 1, 2)
    x = _adain(quant, lq).to(lq.dtype)
    fuse = {m.fuse_generator_block[s] for s in m.connect_list}
    for i, block in enumerate(m.generator.blocks):
        x = block(x)
        if i in fuse and w > 0:
            x = m.fuse_convs_dict[str(x.shape[-1])](enc.pop(str(x.shape[-1])), x, w)
    return x
