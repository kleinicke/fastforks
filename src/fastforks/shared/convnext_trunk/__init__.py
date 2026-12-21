"""ConvNeXt (V1) trunk as fvm_conv / fvm_seg kernel calls (fastforks; shared by the ConvNeXt families).

`Trunk(net, device)` reads the weights out of a timm `ConvNeXt` (or one in the original `downsample_layers` / `stages`
layout: DINOv3's, FlexGlue's) and runs stem, stages and downsampling on fp16
channels-last activations: stem convolution + its LayerNorm as one fvm_seg `stem_ln_h` pass (`stem_ln`: fp32 sums
and statistics from the float32 image; fvm_conv's fp16 sums and the fp16 conv output were amplified by that LayerNorm,
results/2026-12-21_flexglue_trunk), the downsampling convolutions and the MLP GEMMs as
fused CUTLASS convolutions (bias + GELU, and LayerScale (folded) + residual in the epilogue), LayerNorms as fvm_seg
`ln_gather_h` (fp32 statistics),
depthwise 7x7 in fp32 accumulation. Per-shape dispatch: GEMMs of at most 600 rows run cuBLAS under `graph_sized` (in
a replayed graph the extra launches are free), depthwise 7x7 of one image runs the tiled `fs` kernel. With `dw_ln`
(a card listing the `dw_conv` library) each block's depthwise 7x7 and LayerNorm run as one `dw_conv.dw7_layer_norm`
launch instead (results/kgap_trt/cnx_dwln).
The caller adds its head and the CUDA graphs.
"""

from __future__ import annotations

import functools
from typing import Any

import torch

_GELU = 5  # fixed: fvm activation code
_LN_ROWS = 8  # fixed: rows (warps) per block of `ln_gather_h`, as measured for DINOv3 ConvNeXt (same kernel, shapes)
_LN_MAX_BLOCKS = 65535 * 8  # fixed: grid cap, the kernel loops over the rest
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

    2 x SMs was the fastest cap at every tested shape (results/2026-12-21_flexglue_trunk).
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
    if hasattr(blk, "conv_dw"):  # timm
        dw, fc1, fc2 = blk.conv_dw, blk.mlp.fc1, blk.mlp.fc2
    else:  # original layout
        dw, fc1, fc2 = blk.dwconv, blk.pwconv1, blk.pwconv2
    w2, b2 = fc2.weight.detach().float(), fc2.bias.detach().float()
    if blk.gamma is not None:  # folded in fp32, then fp16
        g = blk.gamma.detach().float()
        w2, b2 = w2 * g[:, None], b2 * g
    dwf = dw.weight[:, 0].permute(1, 2, 0).reshape(49, -1)  # [(ky, kx), C]: the `fs` kernel's weights
    return (
        _h(dw.weight[:, 0].permute(1, 2, 0).contiguous(), dev),
        _h(dw.bias, dev),
        _h(blk.norm.weight, dev),
        _h(blk.norm.bias, dev),
        _w4(fc1.weight, dev),
        _h(fc1.bias, dev),
        _w4(w2, dev),
        _h(b2, dev),
        dwf.detach().half().float().contiguous().to(dev),
        dw.bias.detach().half().float().contiguous().to(dev),
    )


class Trunk:
    """The stages of a ConvNeXt: normalised `[B, 3, H, W]` float32 -> stage-4 map `[B, C, H/32, W/32]` fp16."""

    def __init__(self, net: Any, dev: torch.device, *, dw_ln: bool = False) -> None:  # noqa: ANN401 - a ConvNeXt
        """Keep the weights of `net` as fp16 channels-last kernel operands on `dev`."""
        from fastforks._optimize import conv_ops  # noqa: PLC0415 - fvm_conv only (not `ops`: all fvm_* libraries)
        from fastforks.kernels import fs, fvm_seg  # noqa: PLC0415

        self.ops = conv_ops
        self.fs = fs.load(dev)
        self.seg = fvm_seg.load(dev)
        self._idx = torch.arange(0, dtype=torch.int32, device=dev)  # identity row index of `ln_gather_h`
        self._old: list[torch.Tensor] = []  # outgrown index buffers a captured graph may still read
        stages = _stages(net)
        self.eps = float(stages[0][0].eps)
        self.dw_ln, self.dw_ln_channels = None, ()
        if dw_ln:
            from fastforks.kernels import dw_conv  # noqa: PLC0415 - optional kernel library

            dw_conv.load(dev)
            self.dw_ln, self.dw_ln_channels = dw_conv.dw7_layer_norm, dw_conv.LN_CHANNELS
        self.stages = []
        with torch.no_grad():
            for i, (norm, conv, blocks) in enumerate(stages):
                w = _w4(conv.weight, dev) if i else stem_weights(conv, dev)
                down = (w, _h(conv.bias, dev), list(conv.stride))
                self.stages.append((down, (_h(norm.weight, dev), _h(norm.bias, dev)), [_block(b, dev) for b in blocks]))

    def _ln(self, x: torch.Tensor, wb: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """LayerNorm over the last dim of a contiguous fp16 tensor (fp32 statistics)."""
        c = x.shape[-1]
        m = x.numel() // c
        if self._idx.numel() < m:  # grows on an eager first call of a larger shape, never while capturing
            self._old = [*self._old, self._idx]  # rebind, not append: atomic vs `release_graphs` from another thread
            self._idx = torch.arange(max(m, 2 * self._idx.numel()), dtype=torch.int32, device=x.device)
        y = torch.empty_like(x)
        grid = (min(-(-m // _LN_ROWS), _LN_MAX_BLOCKS), 1, 1)
        self.seg.launch("ln_gather_h", grid, (32 * _LN_ROWS, 1, 1), x, self._idx, wb[0], wb[1], y, m, c, self.eps)
        return y

    def _dw(
        self, x: torch.Tensor, dw: torch.Tensor, dwb: torch.Tensor, dwf: torch.Tensor, dbf: torch.Tensor
    ) -> torch.Tensor:
        """Depthwise 7 x 7 conv + bias of a channels-last fp16 map: the tiled `fs` kernel for one image."""
        b, c, h, w = x.shape
        if b != 1:
            return self.ops.dwconv(x, dw, dwb, [1, 1], [3, 3], 0)
        x = x.contiguous(memory_format=torch.channels_last)
        y = torch.empty_like(x)
        self.fs.launch("dwconv7_nhwc", ((w + 31) // 32, (h + 15) // 16, c // 8), (8, 16, 1), x, dwf, dbf, y, h, w, c)
        return y

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """The stage-4 map of a normalised batch (call under `fp16_accumulate()`, `graph_sized()`, no autocast)."""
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
                x = self._ln(x.permute(0, 2, 3, 1), norm).permute(0, 3, 1, 2)
                x = ops.conv_fused(x, wd, bd, None, [0, 0], sd, 0)
            for dw, dwb, nw, nb, w1, b1, w2, b2, dwf, dbf in blocks:
                if self.dw_ln is not None and x.shape[1] in self.dw_ln_channels:
                    h = self.dw_ln(x, dw, dwb, nw, nb, self.eps)
                else:
                    h = self._ln(self._dw(x, dw, dwb, dwf, dbf).permute(0, 2, 3, 1), (nw, nb))
                h = ops.lin(h, w1, b1, act=_GELU)
                x = ops.lin(h, w2, b2, res=x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            out.append(x)
        return out

    def release(self) -> None:
        """Drop the outgrown index buffers (after the graphs that read them are released)."""
        self._old = []
