"""PP-OCRv5 runners: Paddle inference weights -> networks and the portable pipeline.

Inference as PaddleX's `OCR` pipeline with the document preprocessor and the text-line orientation classifier off
(PaddleOCR 3 `PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False,
use_textline_orientation=False)`): DB detector at the input size rounded to multiples of 32 (short side at least
64), DB boxes, reading order, perspective crops of the text lines, CTC recogniser in batches of 6 crops sorted by
aspect ratio, greedy CTC decoding (`fastforks.ocr._runner`). Both networks see BGR, as upstream reads images with
OpenCV.

`portable`: the networks in plain PyTorch (`net/`), float32 or float16; the integer steps (resizes, boxes, crops)
are bit-exact to OpenCV / pyclipper.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from fastforks._core.checkpoint import load_strict
from fastforks._core.runner import host
from fastforks._core.upload import to_device
from fastforks._optimize import conv_ops
from fastforks.kernels import fvm_conv, ocr_levels
from fastforks.ocr import _crop
from fastforks.ocr._runner import (
    DET_MEAN,
    DET_STD,
    MAX_CANDIDATES,
    Forward,
    Runner,
    ctc_best,
    ctc_decode_best,
    det_input,
    levels,
    line_crops,
    rec_batches,
    text_boxes,
)
from fastforks.shared import mlx_wrap
from fastforks.shared.cnn_kernels import prepare_generic
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.paddle_params import read, state_dict

from .net import build
from .net.backbones import _HGBlock, _LCBlock, _LightConvBN, _RepLayer
from .net.heads import _DBBranch
from .net.layers import ConvBN, LearnableAffineBlock, freeze_affine
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from fastforks.ocr._runner import Context

REC_BATCH = 6  # fixed: PaddleX OCR pipeline `TextRecognition.batch_size`
FP16_NECK_SCALE = 256.0  # fixed: a power of two (exact); the server neck's ~1.5e6 peaks -> ~6e3 in float16
_DETECTOR_GRAPH_PIXELS = 1 << 20


def _net(kind: str, program: Path, params: Path, *, server: bool, classes: int = 0) -> torch.nn.Module:
    net, layers = build(kind, server, classes)
    arrays = state_dict(read(program, params), layers)
    state = {k: torch.from_numpy(v.copy()) for k, v in arrays.items()}
    load_strict(net, state, f"PP-OCRv5 {kind} weights", not_in_checkpoint=("num_batches_tracked",))
    return net.eval()


class Portable(Runner):
    """The PP-OCRv5 networks in plain PyTorch, float32 or float16."""

    Params = Params
    dtypes = ("float32", "float16")
    _levels = staticmethod(levels)
    _crop_quads = staticmethod(_crop.crop_quads)
    _labels = None  # components' own labelling
    _rec_lines = None  # rec_batches' own resize
    compiled_methods = ("_detect", "_recognise")  # the networks; boxes, crops and decoding stay eager
    max_candidates = MAX_CANDIDATES  # DB contours scored per page

    def __init__(self, ctx: Context) -> None:
        """Build both networks."""
        super().__init__(ctx)
        det_program, det_params, rec_program, rec_params, rec_config = ctx.weights()
        chars = json.loads(rec_config.read_text(encoding="utf-8"))["PostProcess"]["character_dict"]
        self.chars = ["", *chars, " "]  # blank, the dictionary, the space (`use_space_char`)
        self.dtype = ctx.torch_dtype
        server = ctx.params.server
        det = _net("det", det_program, det_params, server=server)
        if self.dtype == torch.float16:
            det.scale_neck(FP16_NECK_SCALE)  # ty: ignore[call-non-callable] - Detector
        self.det = det.to(ctx.device, self.dtype)
        rec = _net("rec", rec_program, rec_params, server=server, classes=len(self.chars))
        self.rec = rec.to(ctx.device, self.dtype)
        if ctx.device.type == "cuda":  # vectorised scalar elementwise kernels, same bits
            freeze_affine(self.det)
            freeze_affine(self.rec)

    @host
    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor | list[str]]:
        """Text lines of a `[1, 3, H, W]` RGB image."""
        p = self.ctx.params
        bgr = self._levels(image)
        page = det_input(bgr)
        recognise = self._page_recogniser(page)
        pred = self._detect(page)
        del page
        quads = text_boxes(
            pred,
            (bgr.shape[-2], bgr.shape[-1]),
            box_threshold=p.box_threshold,
            unclip_ratio=p.unclip_ratio,
            max_candidates=self.max_candidates,
            labels=self._labels,
        )
        crops = line_crops(bgr, quads, self._crop_quads)
        texts, scores = [""] * len(crops), np.zeros(len(crops), np.float32)
        # every batch queued before the first is read back: decoding one batch on the host would idle the device
        best = [(ids, ctc_best(recognise(x))) for ids, x in rec_batches(crops, REC_BATCH, self._rec_lines)]
        for ids, (bp, bk) in best:
            t, s = ctc_decode_best(bp, bk, self.chars)
            for k, i in enumerate(ids):
                texts[i], scores[i] = t[k], s[k]
        dev = image.device
        return {
            "boxes": to_device(torch.from_numpy(quads.astype(np.float32)), dev),
            "texts": texts,
            "scores": to_device(torch.from_numpy(scores), dev),
        }

    def _detect(self, x: torch.Tensor) -> torch.Tensor:
        """Detector map `[h, w]` of the normalised input `[1, 3, h, w]`."""
        return self.det(x.to(self.dtype))[0]

    def _recognise(self, x: torch.Tensor) -> torch.Tensor:
        """Class probabilities `[b, T, classes]` of a recogniser batch `[b, 3, 48, W]`."""
        return self.rec(x.to(self.dtype))

    def _page_recogniser(self, _page: torch.Tensor, /) -> Callable[[torch.Tensor], torch.Tensor]:
        return self._recognise

    def module(self) -> torch.nn.Module:
        """The detector with its normalisation: `[B, 3, h, w]` RGB in `[0, 1]` (multiples of 32) -> map `[B, h, w]`."""
        mean = torch.tensor(DET_MEAN[::-1], device=self.ctx.device).view(1, 3, 1, 1)
        std = torch.tensor(DET_STD[::-1], device=self.ctx.device).view(1, 3, 1, 1)

        def forward(net: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
            x = ((image - mean) / std).flip(1)  # RGB statistics reversed, then BGR as the detector takes it
            return net(x.to(self.dtype)).float()

        return Forward(self.det, forward)


def _affine(lab: LearnableAffineBlock) -> tuple[float, float]:
    return lab.consts if lab.consts is not None else (lab.scale.item(), lab.bias.item())


@torch.no_grad()
def fold_affine(net: torch.nn.Module) -> None:
    """Fold PP-LCNetV3's learnable affine blocks into the convolutions next to them, in place (float32 maths).

    Each `_RepLayer`'s `lab` (`s * conv(x) + b`) goes into its conv's weight and bias; a depthwise layer's `act_lab`
    goes into the pointwise conv after it where no SE sits between (a 1 x 1 conv has no zero padding, so
    `W (a x + c) = a W x + c W 1` everywhere). The other `act_lab`s precede a padded conv or the SE and stay. Each
    fold removes two elementwise passes over the activations. In float16 the outputs stay as close to the float32
    network as the unfolded ones (four rendered 1080p pages: boxes within 3 px both, 2 vs 1 of 144 lines read
    differently; the detector map moves more, its boxes less).
    """

    def bias(conv: torch.nn.Conv2d) -> torch.Tensor:
        return cast("torch.Tensor", conv.bias)  # every `_RepLayer` conv has one (Paddle's re-parameterised export)

    for block in net.modules():
        if isinstance(block, _RepLayer):
            s, b = _affine(block.lab)
            conv = block.conv
            bias(conv).copy_(bias(conv).float() * s + b)
            conv.weight.copy_(conv.weight.float() * s)
            block.lab.consts = (1.0, 0.0)
        if (
            isinstance(block, _LCBlock)
            and isinstance(block.se, torch.nn.Identity)
            and block.dw_conv.act_lab is not None
        ):
            a, c = _affine(block.dw_conv.act_lab)
            pw = block.pw_conv.conv
            w = pw.weight.float()
            bias(pw).copy_(bias(pw).float() + c * w.sum((1, 2, 3)))
            pw.weight.copy_(w * a)
            block.dw_conv.act_lab.consts = (1.0, 0.0)


@torch.no_grad()
def fold_head_bn(net: torch.nn.Module) -> None:
    """Fold the DB head's BatchNorms into the (transposed) convolutions before them, in place (float32 maths).

    `bn(conv(x))` with running statistics is `conv` with its weights scaled and a bias per output channel, so the
    two full-resolution BatchNorm passes of the head vanish.
    """
    for branch in net.modules():
        if not isinstance(branch, _DBBranch):
            continue
        for conv_name, bn_name in (("conv1", "conv_bn1"), ("conv2", "conv_bn2")):
            conv, bn = getattr(branch, conv_name), getattr(branch, bn_name)
            scale = bn.weight.float() * (bn.running_var.float() + bn.eps).rsqrt()
            shift = bn.bias.float() - bn.running_mean.float() * scale
            w = conv.weight.float()
            out_axis = 1 if isinstance(conv, torch.nn.ConvTranspose2d) else 0
            shape = [1] * w.ndim
            shape[out_axis] = -1
            b = conv.bias.float() * scale + shift if conv.bias is not None else shift
            conv.weight.copy_(w * scale.view(shape))
            conv.bias = torch.nn.Parameter(b.to(conv.weight.dtype), requires_grad=False)
            setattr(branch, bn_name, torch.nn.Identity())


_HARDSWISH = 4  # fixed: fvm_conv's epilogue code of hardswish
_CL = torch.channels_last


class _FvmRep(torch.nn.Module):
    """A folded `_RepLayer` (`fold_affine`) on fvm_conv, float16 channels-last: conv + bias + hardswish in one kernel.

    Depthwise layers run `dwconv` (float32 accumulation, as PyTorch's kernel), the 1 x 1 layers `conv_fused`; an
    `act_lab` that is still there is one `affine_act` pass. 1080p page (22 lines): recogniser 55.7 -> 23.9 ms, detector
    7.1 -> 5.9 ms; texts as before and the recogniser's argmax as close to float32 (3 vs 5 of 7.4k positions differ).
    """

    def __init__(self, layer: _RepLayer) -> None:
        super().__init__()
        conv = layer.conv
        if _affine(layer.lab) != (1.0, 0.0) or conv.bias is None:
            msg = "_FvmRep: fold_affine first"
            raise ValueError(msg)
        self.depthwise = conv.groups == conv.in_channels > 1
        self.stride, self.padding = conv.stride, conv.padding
        self.act = _HARDSWISH if layer.act else 0
        w = conv.weight.detach()
        self.weight = w[:, 0].permute(1, 2, 0).contiguous() if self.depthwise else w.contiguous(memory_format=_CL)
        self.bias = conv.bias.detach()
        a, c = _affine(layer.act_lab) if layer.act_lab is not None else (1.0, 0.0)
        k = conv.out_channels
        self.affine = None
        if (a, c) != (1.0, 0.0):
            self.affine = (w.new_full((k,), a, dtype=torch.float32), w.new_full((k,), c, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.depthwise:
            y = conv_ops.dwconv(x, self.weight, self.bias, self.stride, self.padding, self.act)
        else:
            y = conv_ops.conv_fused(x, self.weight, self.bias, None, self.padding, self.stride, self.act)
        return y if self.affine is None else conv_ops.affine_act(y, *self.affine, 0)


_ACT_CODES = {torch.nn.Identity: 0, torch.nn.ReLU: 1, torch.nn.SiLU: 3}  # fixed: fvm_conv's epilogue codes


class _FvmConvBN(torch.nn.Module):
    """A float16 `ConvBN` on fvm_conv, channels-last: BatchNorm folded into the conv, bias + activation in its epilogue.

    Depthwise convs run `dwconv` (float32 accumulation).
    """

    @torch.no_grad()
    def __init__(self, layer: ConvBN) -> None:
        super().__init__()
        conv, bn = layer.conv, layer.bn
        s = bn.weight.float() * torch.rsqrt(bn.running_var.float() + bn.eps)
        self.bias = (bn.bias.float() - bn.running_mean.float() * s).half()
        w = (conv.weight.float() * s[:, None, None, None]).half()
        self.depthwise = conv.groups == conv.in_channels > 1
        self.stride, self.padding = conv.stride, conv.padding
        self.act = _ACT_CODES[type(layer.act)]
        self.out_channels = conv.out_channels
        self.weight = w[:, 0].permute(1, 2, 0).contiguous() if self.depthwise else w.contiguous(memory_format=_CL)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.depthwise:
            return conv_ops.dwconv(x, self.weight, self.bias, self.stride, self.padding, self.act)
        return conv_ops.conv_fused(x, self.weight, self.bias, None, self.padding, self.stride, self.act)


def _fvm_ready(layer: ConvBN) -> bool:
    conv = layer.conv
    c, k, g = conv.in_channels, conv.out_channels, conv.groups
    return (
        type(layer.act) in _ACT_CODES
        and conv.bias is None
        and conv.dilation == (1, 1)
        and c % 8 == 0
        and k % 8 == 0
        and (g == 1 or g == c == k)
    )


class _FvmHGBlock(torch.nn.Module):
    """A `_HGBlock` on `_FvmConvBN` layers without the concatenation: the same values, written in place.

    Each layer writes its output into its channel slice of one channels-last buffer (`conv_fused_into`; a light
    layer's output is copied there) and the next layer reads the slice in place.
    """

    def __init__(self, block: _HGBlock) -> None:
        super().__init__()
        self.layers, self.squeeze, self.excitation = block.layers, block.squeeze, block.excitation
        self.identity = block.identity
        self.mid = sum(_out_channels(m) for m in block.layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        buf = torch.empty((n, c + self.mid, h, w), dtype=x.dtype, device=x.device, memory_format=_CL)
        buf[:, :c].copy_(x)
        y, o = x, c
        for layer in self.layers:
            k = _out_channels(layer)
            out = buf[:, o : o + k]
            if isinstance(layer, _FvmConvBN):
                conv_ops.conv_fused_into(y, layer.weight, layer.bias, None, layer.padding, layer.stride, layer.act, out)
            else:
                out.copy_(layer(y))
            y, o = out, o + k
        y = self.excitation(self.squeeze(buf))
        return y + x if self.identity else y


def _out_channels(layer: torch.nn.Module) -> int:
    return layer.conv2.out_channels if isinstance(layer, _LightConvBN) else layer.out_channels


def fvm_conv_bns(net: torch.nn.Module) -> int:
    """Swap each `ConvBN` of a float16 CUDA net that fvm_conv can run for `_FvmConvBN`, in place; return the count.

    An `_HGBlock` whose convs all moved becomes an `_FvmHGBlock`.
    """
    n = 0
    for parent in list(net.modules()):
        for name, child in parent.named_children():
            if isinstance(child, ConvBN) and _fvm_ready(child):
                setattr(parent, name, _FvmConvBN(child))
                n += 1
    for parent in list(net.modules()):
        for name, child in parent.named_children():
            convs = [m for m in child.modules() if isinstance(m, (ConvBN, _FvmConvBN))]
            if isinstance(child, _HGBlock) and all(isinstance(m, _FvmConvBN) for m in convs):
                setattr(parent, name, _FvmHGBlock(child))
    return n


def fvm_rep_layers(net: torch.nn.Module) -> None:
    """Swap every (folded) `_RepLayer` of a float16 CUDA PP-LCNetV3 for `_FvmRep`, in place."""
    for block in net.modules():
        if isinstance(block, _LCBlock):
            block.dw_conv = _FvmRep(block.dw_conv)  # ty: ignore[invalid-assignment] - same call signature
            block.pw_conv = _FvmRep(block.pw_conv)  # ty: ignore[invalid-assignment]


class Kernels(Portable):
    """Run the convolution blocks with fused CUDA kernels; the mobile networks' affine blocks folded (`fold_affine`).

    In float16 the mobile networks' rep layers run on fvm_conv (`_FvmRep`), the server networks' ConvBN layers and HGNet
    blocks too (`_FvmConvBN`, `_FvmHGBlock`; 1080p page: 183 -> 126 ms).
    """

    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Prepare the convolution blocks for inference."""
        super().__init__(ctx)
        if ctx.params.server:
            if self.dtype == torch.float16 and ctx.device.type == "cuda":
                fvm_conv.load(ctx.device)
                fvm_conv_bns(self.det)
                fvm_conv_bns(self.rec)
            prepare_generic(self.det, ctx.device)
            prepare_generic(self.rec, ctx.device)
        else:
            fold_affine(self.det)
            fold_affine(self.rec)
            fold_head_bn(self.det)
            if self.dtype == torch.float16 and ctx.device.type == "cuda":
                fvm_conv.load(ctx.device)
                fvm_rep_layers(self.det)
                fvm_rep_layers(self.rec)
        self.det_graphs = SmallShapeGraphs(super()._detect, pixels=_DETECTOR_GRAPH_PIXELS)
        self.rec_graphs = SmallShapeGraphs(super()._recognise, pixels=2**22)

    _levels = staticmethod(ocr_levels.levels)
    _crop_quads = staticmethod(_crop.crop_quads_kernel)
    _labels = staticmethod(ocr_levels.min_labels)
    _rec_lines = staticmethod(ocr_levels.rec_lines)

    def _detect(self, x: torch.Tensor) -> torch.Tensor:
        return self.det_graphs(x)

    def _recognise(self, x: torch.Tensor) -> torch.Tensor:
        return self.rec_graphs(x)

    def _page_recogniser(self, page: torch.Tensor, /) -> Callable[[torch.Tensor], torch.Tensor]:
        if page.shape[0] * page.shape[-2] * page.shape[-1] <= _DETECTOR_GRAPH_PIXELS:
            return self._recognise
        # Retire recognition graphs before the large detector allocates its activations.
        self.rec_graphs.release()
        return super()._recognise

    def release_graphs(self) -> None:
        """Release captured activation buffers."""
        self.det_graphs.release()
        self.rec_graphs.release()


class _Scaled(Portable):
    """The float16 neck scaling applied to the float32 twin that the MLX port converts."""

    def __init__(self, ctx: Context) -> None:
        """Build the networks; scale the neck when the run dtype is float16."""
        super().__init__(ctx)
        if mlx_wrap.run_dtype(ctx) == "float16" and self.dtype != torch.float16:
            self.det.scale_neck(FP16_NECK_SCALE)  # ty: ignore[call-non-callable] - Detector


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written networks replace
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_Scaled, attrs=("det", "rec"))}
