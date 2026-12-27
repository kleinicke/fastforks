"""ConvNeXt (V1) trunk as fvm_conv / fvm_seg kernel calls (fastforks; shared by the ConvNeXt families).

`Trunk(net, device)` reads the weights out of a timm `ConvNeXt` (or one in the original `downsample_layers` / `stages`
layout: DINOv3's, FlexGlue's) and runs stem, stages and downsampling on fp16
channels-last activations: stem convolution + its LayerNorm as one fvm_seg `stem_ln_h` pass (`stem_ln`: fp32 sums
and statistics from the float32 image; fvm_conv's fp16 sums and the fp16 conv output were amplified by that LayerNorm),
the downsampling convolutions and the MLP GEMMs as
fused convolutions (bias + GELU, and LayerScale (folded) + residual in the epilogue), LayerNorms on `torch_ln`,
the depthwise convolutions on `dw_conv`.
The caller adds its head and the CUDA graphs.
"""

from __future__ import annotations

import functools
from typing import Any

import torch

from fastforks.kernels import torch_ln

_STEM_MAX_K = 256  # fixed: `stem_ln_h` holds at most 4 x 32 channel pairs per lane
_STEM_BLOCKS_PER_SM = 2  # fixed: resident 256-thread blocks of `stem_ln_h` (118 registers); grid = one wave


def _h(t: torch.Tensor | None, dev: torch.device) -> torch.Tensor:
    assert t is not None  # noqa: S101 - every conv / norm / linear of timm's ConvNeXt has a bias
    return t.detach().half().to(dev)


def _w4(w: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Linear `[N, K]` or conv weight as a channels-last fp16 conv weight `[N, K, R, S]`."""
    w = w.detach().half()
    return (w[:, :, None, None] if w.dim() == 2 else w).contiguous(memory_format=torch.channels_last).to(dev)  # noqa: PLR2004


def stem_weights(conv: Any, dev: torch.device) -> torch.Tensor:  # noqa: ANN401 - a ConvNeXt stem nn.Conv2d
    """The stem conv weight as `stem_ln`'s fp16 `[48, K]` operand ((ky, kx, c) order)."""
    k = conv.out_channels
    if (conv.in_channels, *conv.kernel_size, *conv.stride) != (3, 4, 4, 4, 4) or k % 2 or k > _STEM_MAX_K:
        msg = f"stem_ln needs Conv2d(3, K, 4, stride=4) with an even K <= {_STEM_MAX_K}, got {conv}"
        raise ValueError(msg)
    return _h(conv.weight.permute(2, 3, 1, 0).reshape(-1, k).contiguous(), dev)  # channels-last: reshape is a view


@functools.cache
def _stem_blocks(device: int) -> int:
    """Grid cap of `stem_ln_h`: one wave of resident blocks, the kernel strides over the rest.

    2 x SMs was the fastest cap at every tested shape.
    """
    return _STEM_BLOCKS_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count


def stem_ln(
    seg: Any,  # noqa: ANN401 - the fvm_seg library
    image: torch.Tensor,
    conv: tuple[torch.Tensor, torch.Tensor],
    norm: tuple[torch.Tensor, torch.Tensor],
    eps: float,
) -> torch.Tensor:
    """`LayerNorm(Conv2d(3, K, 4, stride=4)(image))` of an NCHW image -> NHWC fp16 `[B, H/4, W/4, K]` in one pass.

    fvm_seg `stem_ln_h`: fp32 sums and statistics from the float32 image; `conv` = (`stem_weights`, fp16 bias), `norm`
    = fp16 LayerNorm (weight, bias).
    """
    weight, bias = conv
    x = image.float().contiguous()
    b, _, h, w = x.shape
    k = weight.shape[1]
    y = torch.empty(b, h // 4, w // 4, k, dtype=torch.half, device=x.device)
    strips = b * (h // 4) * -(-(w // 4) // 8)  # 8 output pixels of a row per warp, 8 warps per block
    grid = (max(1, min(-(-strips // 8), _stem_blocks(x.device.index))), 1, 1)
    seg.launch("stem_ln_h", grid, (256, 1, 1), x, weight, bias, norm[0], norm[1], y, b, h, w, k, eps)
    return y


def _stages(net: Any) -> list[tuple[Any, Any, list[Any]]]:  # noqa: ANN401 - a ConvNeXt
    """(downsampling LayerNorm, conv, blocks) per stage, of a timm or an original-layout ConvNeXt."""
    if hasattr(net, "downsample_layers"):  # original layout: [conv, norm] stem, [norm, conv] downsampling
        return [
            ((dl[1], dl[0]) if i == 0 else (dl[0], dl[1])) + (list(st),)
            for i, (dl, st) in enumerate(zip(net.downsample_layers, net.stages, strict=True))
        ]
    return [
        ((net.stem[1], net.stem[0]) if i == 0 else (st.downsample[0], st.downsample[1])) + (list(st.blocks),)
        for i, st in enumerate(net.stages)
    ]


def _block(blk: Any, dev: torch.device) -> tuple[torch.Tensor, ...]:  # noqa: ANN401 - a ConvNeXt block
    """Depthwise weight as `[7, 7, C]` (fvm) + bias, LayerNorm, fc1, fc2 * LayerScale."""
    from fastforks._optimize.conv_ops import rsc  # noqa: PLC0415 - kernels mode only

    if hasattr(blk, "conv_dw"):  # timm
        dw, fc1, fc2 = blk.conv_dw, blk.mlp.fc1, blk.mlp.fc2
    else:  # original layout
        dw, fc1, fc2 = blk.dwconv, blk.pwconv1, blk.pwconv2
    w2, b2 = fc2.weight.detach().float(), fc2.bias.detach().float()
    if blk.gamma is not None:  # folded in fp32, then fp16
        g = blk.gamma.detach().float()
        w2, b2 = w2 * g[:, None], b2 * g
    return (
        _h(rsc(dw.weight), dev),
        _h(dw.bias, dev),
        _h(blk.norm.weight, dev),
        _h(blk.norm.bias, dev),
        _w4(fc1.weight, dev),
        _h(fc1.bias, dev),
        _w4(w2, dev),
        _h(b2, dev),
    )


class Trunk:
    """The stages of a ConvNeXt: normalised `[B, 3, H, W]` float32 -> stage-4 map `[B, C, H/32, W/32]` fp16."""

    def __init__(self, net: Any, dev: torch.device) -> None:  # noqa: ANN401 - a ConvNeXt
        """Keep the weights of `net` as fp16 channels-last kernel operands on `dev`."""
        from fastforks._optimize import conv_ops  # noqa: PLC0415 - fvm_conv only (not `ops`: all fvm_* libraries)
        from fastforks.kernels import fvm_seg  # noqa: PLC0415

        self.ops = conv_ops
        self.seg = fvm_seg.load(dev)
        stages = _stages(net)
        self.eps = float(stages[0][0].eps)
        self.stages = []
        with torch.no_grad():
            for i, (norm, conv, blocks) in enumerate(stages):
                w = _w4(conv.weight, dev) if i else stem_weights(conv, dev)
                down = (w, _h(conv.bias, dev), list(conv.stride))
                self.stages.append((down, (_h(norm.weight, dev), _h(norm.bias, dev)), [_block(b, dev) for b in blocks]))

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """The stage-4 map of a normalised batch (call without autocast)."""
        return self.features(image)[-1]

    def features(self, image: torch.Tensor) -> list[torch.Tensor]:
        """Every stage's output map (fp16, channels-last) of a normalised batch, called as `__call__`."""
        ops = self.ops
        out = []
        x = image
        for i, ((wd, bd, sd), norm, blocks) in enumerate(self.stages):
            if i == 0:
                x = stem_ln(self.seg, x, (wd, bd), norm, self.eps).permute(0, 3, 1, 2)
            else:
                x = torch_ln.norm_rows(x.permute(0, 2, 3, 1), *norm, self.eps).permute(0, 3, 1, 2)
                x = ops.conv_fused(x, wd, bd, None, [0, 0], sd, 0)
            for dw, dwb, nw, nb, w1, b1, w2, b2 in blocks:
                h = ops.dwconv(x, dw, dwb, padding=(3, 3)).permute(0, 2, 3, 1)
                h = torch_ln.norm_rows(h, nw, nb, self.eps)
                h = ops.lin(h, w1, b1, act=ops.GELU)
                x = ops.lin(h, w2, b2, res=x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            out.append(x)
        return out
