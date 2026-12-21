"""ConvNeXt (V1) trunk as fvm_conv / fvm_seg kernel calls (fastforks; shared by the ConvNeXt families).

`Trunk(net, device)` reads the weights out of a timm `ConvNeXt` (or one in the original `downsample_layers` / `stages`
layout: DINOv3's, FlexGlue's) and runs stem, stages and downsampling on fp16
channels-last activations: the stem convolution on cuDNN (fp32 sums: with fvm_conv's fp16 sums the stem LayerNorm
amplified the error, FlexGlue descriptor relative error 0.0066 -> 0.0051, results/2026-12-21_flexglue_trunk), the
downsampling convolutions and the MLP GEMMs as fused CUTLASS convolutions (bias + GELU, and LayerScale (folded) +
residual in the epilogue), LayerNorms as fvm_seg `ln_gather_h` (fp32 statistics),
depthwise 7x7 in fp32 accumulation. Per-shape dispatch: GEMMs of at most 600 rows run cuBLAS under `graph_sized` (in
a replayed graph the extra launches are free), depthwise 7x7 of one image runs the tiled `fs` kernel. With `dw_ln`
(a card listing the `dw_conv` library) each block's depthwise 7x7 and LayerNorm run as one `dw_conv.dw7_layer_norm`
launch instead (results/kgap_trt/cnx_dwln).
The caller adds its head and the CUDA graphs.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

_GELU = 5  # fixed: fvm activation code
_LN_ROWS = 8  # fixed: rows (warps) per block of `ln_gather_h`, as measured for DINOv3 ConvNeXt (same kernel, shapes)
_LN_MAX_BLOCKS = 65535 * 8  # fixed: grid cap, the kernel loops over the rest
_IN_CHANNELS = 8  # fixed: `input_nhwc8` pads the image's channels to 8


def _h(t: torch.Tensor | None, dev: torch.device) -> torch.Tensor:
    assert t is not None  # noqa: S101 - every conv / norm / linear of timm's ConvNeXt has a bias
    return t.detach().half().to(dev)


def _w4(w: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Linear `[N, K]` or conv weight as a channels-last fp16 conv weight `[N, K, R, S]`."""
    w = w.detach().half()
    return (w[:, :, None, None] if w.dim() == 2 else w).contiguous(memory_format=torch.channels_last).to(dev)  # noqa: PLR2004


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
                w = conv.weight if i else F.pad(conv.weight, (0, 0, 0, 0, 0, _IN_CHANNELS - conv.in_channels))
                down = (_w4(w, dev), _h(conv.bias, dev), list(conv.stride))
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
        x = ops.input_nhwc8(image)
        for i, ((wd, bd, sd), norm, blocks) in enumerate(self.stages):
            if i == 0:  # cuDNN: fp32 sums (fvm_conv's are fp16 here), which the LayerNorm after the stem amplifies
                x = F.conv2d(x, wd, bd, sd)
                x = self._ln(x.permute(0, 2, 3, 1), norm).permute(0, 3, 1, 2)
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
