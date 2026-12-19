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

import itertools
import json
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.patch import base_type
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
    det_size,
    levels,
    line_crops,
    rec_batches,
    text_boxes,
)
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import bn_scale_shift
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

    from .net import Detector, Recognizer
    from .net.backbones import _SE, PPHGNetV2B4, PPLCNetV3
    from .net.heads import CTCHead, DBHead
    from .net.necks import LKPAN, RSEFPN, _IntraCL, _RSELayer

REC_BATCH = 6  # fixed: PaddleX OCR pipeline `TextRecognition.batch_size`
FP16_NECK_SCALE = 256.0  # fixed: a power of two (exact); the server neck's ~1.5e6 peaks -> ~6e3 in float16
_DETECTOR_GRAPH_PIXELS = 1 << 20


def _net(kind: str, program: Path, params: Path, *, server: bool, classes: int = 0) -> torch.nn.Module:
    net, layers = build(kind, server, classes)
    arrays = state_dict(read(program, params), layers)
    state = {k: torch.from_numpy(v.copy()) for k, v in arrays.items()}
    load_strict(net, state, f"PP-OCRv5 {kind} weights", not_in_checkpoint=("num_batches_tracked",))
    return net.eval()


def det_page(bgr: torch.Tensor, dtype: torch.dtype, *, channels_last: bool = False) -> torch.Tensor:
    """`det_input(bgr).to(dtype)` of a uint8 BGR CUDA page in one kernel launch (same bits)."""
    return ocr_levels.det_page(bgr, det_size(*bgr.shape[-2:]), DET_MEAN, DET_STD, dtype, channels_last=channels_last)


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
        page = self._det_input(bgr)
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
        best = [(ids, self._ctc_best(recognise(x))) for ids, x in rec_batches(crops, REC_BATCH, self._rec_lines)]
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

    def _det_input(self, bgr: torch.Tensor) -> torch.Tensor:
        """The detector input `[1, 3, h, w]` of the uint8 BGR page `[1, 3, H, W]` (`det_input`)."""
        return det_input(bgr)

    def _detect(self, x: torch.Tensor) -> torch.Tensor:
        """Detector map `[h, w]` of the normalised input `[1, 3, h, w]`."""
        return self.det(x.to(self.dtype))[0]

    def _recognise(self, x: torch.Tensor) -> torch.Tensor:
        """Class probabilities `[b, T, classes]` of a recogniser batch `[b, 3, 48, W]` (`Kernels`: logits)."""
        return self.rec(x.to(self.dtype))

    def _ctc_best(self, out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`ctc_best` of a `_recognise` output."""
        return ctc_best(out)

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
            scale, shift = bn_scale_shift(bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps)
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

    Depthwise layers run `_depthwise` (float32 accumulation, as PyTorch's kernel), the 1 x 1 layers `conv_fused`; an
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
        self.stride, self.padding = _geometry(conv)
        self.act = _HARDSWISH if layer.act else 0
        self.nhwc = _dw_nhwc(conv, self.act)
        w = conv.weight.detach()
        self.weight = w[:, 0].permute(1, 2, 0).contiguous() if self.depthwise else w.contiguous(memory_format=_CL)
        self.bias = conv.bias.detach()
        a, c = _affine(layer.act_lab) if layer.act_lab is not None else (1.0, 0.0)
        k = conv.out_channels
        self.affine: tuple[torch.Tensor, torch.Tensor] | None = None
        self.consts: tuple[float, float] | None = None
        if (a, c) != (1.0, 0.0):
            self.affine = (w.new_full((k,), a, dtype=torch.float32), w.new_full((k,), c, dtype=torch.float32))
            self.consts = (a, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.depthwise:
            return _depthwise(self, x)
        y = conv_ops.conv_fused(x, self.weight, self.bias, None, self.padding, self.stride, self.act)
        return y if self.affine is None else conv_ops.affine_act(y, *self.affine, 0)


def _geometry(conv: torch.nn.Conv2d) -> tuple[tuple[int, int], tuple[int, int]]:
    """A conv's `(stride, padding)` as pairs (its padding is never a string here)."""
    return cast("tuple[int, int]", conv.stride), cast("tuple[int, int]", conv.padding)


def _dw_nhwc(conv: torch.nn.Conv2d, act: int) -> bool:
    """Whether a depthwise conv fits `ocr_levels.depthwise_nhwc` (`DW_TAPS`: 3 / 5 / 7 / 9 taps, stride 1 or (2, 1))."""
    k = conv.kernel_size
    return (
        conv.groups == conv.in_channels > 1
        and k[0] == k[1]
        and (k[0], *conv.stride) in ocr_levels.DW_TAPS
        and act in {0, 1, 4}
    )


def _depthwise(layer: _FvmRep | _FvmConvBN, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """A folded depthwise layer (+ its affine) on `ocr_levels.depthwise_nhwc` where it fits, else on fvm_conv.

    Bit-equal; `out` is a channel slice to write into. v5-server's 5 x 5 layers of a rec batch 97 -> 55 us, of the
    detector 56 -> 38 us.
    """
    consts = getattr(layer, "consts", None)
    if layer.nhwc:
        y = ocr_levels.depthwise_nhwc(
            x, layer.weight, layer.bias, layer.padding, layer.act, stride=layer.stride, affine=consts, out=out
        )
        if y is not None:
            return y
    y = conv_ops.dwconv(x, layer.weight, layer.bias, layer.stride, layer.padding, layer.act)
    if consts is not None:  # an `_FvmRep` with its affine
        y = conv_ops.affine_act(y, *cast("tuple[torch.Tensor, torch.Tensor]", layer.affine), 0)
    if out is not None:
        conv_ops.copy_into(out, y)
    return y if out is None else out


_ACT_CODES = {torch.nn.Identity: 0, torch.nn.ReLU: 1, torch.nn.SiLU: 3}  # fixed: fvm_conv's epilogue codes


class _FvmConvBN(torch.nn.Module):
    """A float16 `ConvBN` on fvm_conv, channels-last: BatchNorm folded into the conv, bias + activation in its epilogue.

    Depthwise convs run `_depthwise` (float32 accumulation).
    """

    @torch.no_grad()
    def __init__(self, layer: ConvBN) -> None:
        super().__init__()
        conv, bn = layer.conv, layer.bn
        s, t = bn_scale_shift(bn.weight, bn.bias, *_running_stats(bn), bn.eps)
        self.bias = t.half()
        w = (conv.weight.float() * s[:, None, None, None]).half()
        self.depthwise = conv.groups == conv.in_channels > 1
        self.stride, self.padding = _geometry(conv)
        self.act = _ACT_CODES[base_type(layer.act)]
        self.nhwc = _dw_nhwc(conv, self.act)
        self.out_channels = conv.out_channels
        self.weight = w[:, 0].permute(1, 2, 0).contiguous() if self.depthwise else w.contiguous(memory_format=_CL)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.depthwise:
            return _depthwise(self, x)
        return conv_ops.conv_fused(x, self.weight, self.bias, None, self.padding, self.stride, self.act)


class _ConvBNCL(torch.nn.Module):
    """A `ConvBN` (cuDNN) with the BatchNorm folded, on a channels-last input: the 3-channel stems fvm_conv cannot run.

    The channels-last copy of the input costs less than cuDNN's NCHW kernel and the BatchNorm pass it saves.
    """

    @torch.no_grad()
    def __init__(self, layer: ConvBN) -> None:
        super().__init__()
        conv = layer.conv
        s, t = _bn_scale_shift(layer.bn, conv.weight)
        self.weight = (conv.weight.float() * s.view(-1, 1, 1, 1)).to(conv.weight.dtype).contiguous(memory_format=_CL)
        self.bias = t.to(conv.weight.dtype)
        self.stride, self.padding, self.groups, self.act = conv.stride, conv.padding, conv.groups, layer.act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous(memory_format=_CL)
        return self.act(F.conv2d(x, self.weight, self.bias, self.stride, self.padding, groups=self.groups))


def _fvm_ready(layer: ConvBN) -> bool:
    conv = layer.conv
    c, k, g = conv.in_channels, conv.out_channels, conv.groups
    return (
        base_type(layer.act) in _ACT_CODES
        and conv.bias is None
        and conv.dilation == (1, 1)
        and c % 8 == 0
        and k % 8 == 0
        and (g == 1 or g == c == k)
    )


class _FvmHGBlock(torch.nn.Module):
    """A `_HGBlock` on `_FvmConvBN` layers without the concatenation: the same values, written in place.

    Each layer writes its output into its channel slice of one channels-last buffer (`conv_fused_into`, or a light
    layer's `_depthwise`) and the next layer reads the slice in place. With `next_mid` set (the next block of
    the stage) the output goes straight into the first channels of the next block's buffer, which then skips its copy.
    """

    def __init__(self, block: _HGBlock) -> None:
        super().__init__()
        self.layers, self.squeeze = block.layers, block.squeeze
        self.excitation = cast("_FvmConvBN", block.excitation)  # `fvm_conv_bns` swapped all of the block's ConvBNs
        self.identity = block.identity
        self.mid = sum(_out_channels(m) for m in block.layers)
        self.next_mid = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        wide = c + self.mid
        if x.stride() == (wide * h * w, 1, wide * w, wide):  # the previous block wrote x into this block's buffer
            buf = x.as_strided((n, wide, h, w), x.stride())
        else:
            buf = torch.empty((n, wide, h, w), dtype=x.dtype, device=x.device, memory_format=_CL)
            conv_ops.copy_into(buf[:, :c], x)
        y, o = x, c
        for layer in self.layers:
            k = _out_channels(layer)
            out = buf[:, o : o + k]
            if isinstance(layer, _FvmConvBN):
                conv_ops.conv_fused_into(y, layer.weight, layer.bias, None, layer.padding, layer.stride, layer.act, out)
            else:  # a light layer: its depthwise conv writes into the slice
                light = cast("_LightConvBN", layer)
                _depthwise(cast("_FvmConvBN", light.conv2), light.conv1(y), out)
            y, o = out, o + k
        y, e = self.squeeze(buf), self.excitation
        if not self.next_mid:
            y = e(y)
            return y + x if self.identity else y
        k = e.out_channels
        out = torch.empty((n, k + self.next_mid, h, w), dtype=x.dtype, device=x.device, memory_format=_CL)[:, :k]
        conv_ops.conv_fused_into(y, e.weight, e.bias, None, e.padding, e.stride, e.act, out)
        return out.add_(x) if self.identity else out


def _fvm_same_max_pool2(x: torch.Tensor) -> torch.Tensor:
    """`same_max_pool2` on fvm_conv: the symmetric pad's output minus its first row and column (358 -> 25 us per batch).

    fvm_conv pads with -inf; the HGNet stem's input is >= 0, so that equals the zero padding.
    """
    return conv_ops.maxpool(x, (2, 2), (1, 1), (1, 1))[:, :, 1:, 1:]


def _fvm_rec_pool(x: torch.Tensor) -> torch.Tensor:
    """`rec_pool` on fvm_conv (bitwise as PyTorch's; 384 -> 125 us per rec batch)."""
    return conv_ops.avgpool(x, (3, 2), (3, 2), (0, 0))


def _out_channels(layer: torch.nn.Module) -> int:
    return cast("_FvmConvBN", layer.conv2 if isinstance(layer, _LightConvBN) else layer).out_channels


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
    _chain_hg_blocks(net)
    return n


def _chain_hg_blocks(net: torch.nn.Module) -> None:
    """Let each `_FvmHGBlock` followed by another one in a stage write its output into that block's buffer."""
    for stage in net.modules():
        if isinstance(stage, torch.nn.Sequential):
            for a, b in itertools.pairwise(stage):
                if isinstance(a, _FvmHGBlock) and isinstance(b, _FvmHGBlock):
                    a.next_mid = b.mid


def fvm_rep_layers(net: torch.nn.Module) -> None:
    """Swap every (folded) `_RepLayer` of a float16 CUDA PP-LCNetV3 for `_FvmRep`, in place."""
    for block in net.modules():
        if isinstance(block, _LCBlock):
            block.dw_conv = _FvmRep(block.dw_conv)  # ty: ignore[invalid-assignment] - same call signature
            block.pw_conv = _FvmRep(block.pw_conv)  # ty: ignore[invalid-assignment]


def _up(x: torch.Tensor, f: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """Nearest upsampling by an integer factor as one channels-last copy (exact), into `out` (a channel slice)."""
    n, c, h, w = x.shape
    if out is None:
        out = torch.empty((n, c, h * f, w * f), dtype=x.dtype, device=x.device, memory_format=_CL)
    src = x.permute(0, 2, 3, 1)[:, :, None, :, None].expand(n, h, f, w, f, c)
    out.permute(0, 2, 3, 1).view(n, h, f, w, f, c).copy_(src)
    return out


def _cl(conv: torch.nn.Module) -> torch.Tensor:
    """A conv's (a `ModuleList` entry's) weight, channels-last."""
    return cast("torch.nn.Conv2d", conv).weight.detach().contiguous(memory_format=_CL)


def _bias(conv: torch.nn.Conv2d) -> torch.Tensor:
    return cast("torch.Tensor", conv.bias)


def _running_stats(bn: torch.nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    return cast("torch.Tensor", bn.running_mean), cast("torch.Tensor", bn.running_var)


def _bn_scale_shift(bn: torch.nn.Module, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Float32 per-channel scale and shift of an eval BatchNorm (`Identity`: 1, 0 on `like`'s device)."""
    if not isinstance(bn, torch.nn.BatchNorm2d):
        return torch.ones((), device=like.device), torch.zeros((), device=like.device)
    return bn_scale_shift(bn.weight, bn.bias, *_running_stats(bn), bn.eps)


class _FvmIntraCL(torch.nn.Module):
    """An `_IntraCL` block on fvm_conv: each k x k + k x 1 + 1 x k triple summed into one k x k conv.

    The 1-D kernels are the middle column / row of the k x k one (same products); the BatchNorm is folded into `ret`,
    its ReLU runs in the epilogue.
    """

    @torch.no_grad()
    def __init__(self, block: _IntraCL) -> None:
        super().__init__()
        self.reduce = (_cl(block.reduce), block.reduce.bias)
        self.convs = []
        for k, c, v, q in (
            (7, block.c7, block.v7, block.q7),
            (5, block.c5, block.v5, block.q5),
            (3, block.c3, block.v3, block.q3),
        ):
            p = k // 2
            w = c.weight.float() + F.pad(v.weight.float(), (p, p, 0, 0)) + F.pad(q.weight.float(), (0, 0, p, p))
            b = _bias(c).float() + _bias(v).float() + _bias(q).float()
            self.convs.append((w.half().contiguous(memory_format=_CL), b.half(), (p, p)))
        s, t = _bn_scale_shift(block.bn, block.ret.weight)
        w = block.ret.weight.float() * s[:, None, None, None]
        self.ret = (w.half().contiguous(memory_format=_CL), (_bias(block.ret).float() * s + t).half())

    def forward(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """`x + relu(bn(ret(...)))`, into `out` (a channel slice) if given."""
        y = conv_ops.conv_fused(x, *self.reduce, None, (0, 0), (1, 1), 0)
        for w, b, p in self.convs:
            y = conv_ops.conv_fused(y, w, b, None, p, (1, 1), 0)
        w, b = self.ret
        if out is None:
            out = conv_ops.conv_fused(y, w, b, None, (0, 0), (1, 1), 1)
        else:
            conv_ops.conv_fused_into(y, w, b, None, (0, 0), (1, 1), 1, out)
        return out.add_(x)


class _FvmLKPAN(torch.nn.Module):
    """The server detector's `LKPAN` neck on fvm_conv, channels-last.

    The top-down and bottom-up adds run in the conv epilogues, the upsampling as copies, and the output is built in
    place of the concatenation.
    """

    @torch.no_grad()
    def __init__(self, neck: LKPAN) -> None:
        super().__init__()
        self.ins = [_cl(c) for c in neck.ins_conv]
        self.inp = [_cl(c) for c in neck.inp_conv]
        self.head = [_cl(c) for c in neck.pan_head_conv]
        self.lat = [_cl(c) for c in neck.pan_lat_conv]
        self.incl = torch.nn.ModuleList(_FvmIntraCL(cast("_IntraCL", b)) for b in neck.incl)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        def conv(x: torch.Tensor, w: torch.Tensor, res: torch.Tensor | None = None, stride: int = 1) -> torch.Tensor:
            p = w.shape[-1] // 2
            return conv_ops.conv_fused(x, w, None, res, (p, p), (stride, stride), 0)

        c2, c3, c4, c5 = x
        in5 = conv(c5, self.ins[3])
        in4 = conv(c4, self.ins[2], _up(in5, 2))
        in3 = conv(c3, self.ins[1], _up(in4, 2))
        in2 = conv(c2, self.ins[0], _up(in3, 2))
        p2, p3, p4, p5 = (conv(t, w) for t, w in zip((in2, in3, in4, in5), self.inp, strict=True))
        del in2, in3, in4, in5
        p3 = conv(p2, self.head[0], p3, 2)
        p4 = conv(p3, self.head[1], p4, 2)
        p5 = conv(p4, self.head[2], p5, 2)
        p2, p3, p4, p5 = (conv(t, w) for t, w in zip((p2, p3, p4, p5), self.lat, strict=True))
        n, q, h, w = p2.shape
        out = torch.empty((n, 4 * q, h, w), dtype=p2.dtype, device=p2.device, memory_format=_CL)
        self.incl[0](p2, out[:, 3 * q :])
        for i, (t, f) in enumerate(((p5, 8), (p4, 4), (p3, 2))):
            _up(self.incl[3 - i](t), f, out[:, i * q : (i + 1) * q])
        return out


def _se_affine(ses: list[_SE]) -> tuple[torch.Tensor, ...]:
    """`_SE`s side by side (block diagonal), float32: `1 + clamp(A relu(B m + b) + a, 0, 1)` on channel means `m`."""
    w1 = torch.block_diag(*[se.conv1.weight.float().flatten(1).T for se in ses])
    w2 = torch.block_diag(*[se.conv2.weight.float().flatten(1).T * se.slope for se in ses])
    b1 = torch.cat([_bias(se.conv1).float() for se in ses])
    return w1, b1, w2, torch.cat([_bias(se.conv2).float() * se.slope + 0.5 for se in ses])


def _se_scale(m: torch.Tensor, se: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """`1 + se(x) / x` from `x`'s float32 channel means `[N, C]` (an `_RSELayer` is `x * (1 + s)`)."""
    w1, b1, w2, b2 = se
    return torch.addmm(b2, torch.addmm(b1, m, w1).relu_(), w2).clamp_(0, 1).add_(1)


def _means(xs: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([x.mean((2, 3), dtype=torch.float32) for x in xs], 1)


class _FvmRSEFPN(torch.nn.Module):
    """The mobile detector's `RSEFPN` neck (with the backbone's 1 x 1 projections) on fvm_conv, channels-last.

    Each projection and the bias-free 1 x 1 `ins_conv` after it are one conv. An `_RSELayer` is `x * (1 + s)`; after a
    1 x 1 conv the SE's channel means follow from the input's (`mean(W x + b) = W mean(x) + b`), so `1 + s` scales the
    conv's weights per image and the top-down add runs in its epilogue. The 3 x 3 `inp_conv` outputs go unscaled into
    the concatenation; their scales are returned with it for `_FvmDBHead`'s first conv, which takes them into its
    weights (zero padding stays zero). The four SEs of each kind run as one (block-diagonal matrices).
    """

    @torch.no_grad()
    def __init__(self, neck: RSEFPN, proj: torch.nn.ModuleList) -> None:
        super().__init__()
        ws, bs = [], []
        ins = cast("list[_RSELayer]", list(reversed(neck.ins_conv)))  # top-down order: c5 first
        inp = cast("list[_RSELayer]", list(reversed(neck.inp_conv)))
        for p, layer in zip(cast("list[torch.nn.Conv2d]", list(reversed(proj))), ins, strict=True):
            w2 = layer.in_conv.weight.float().flatten(1)  # [k, m]
            ws.append(w2 @ p.weight.float().flatten(1))
            bs.append(w2 @ _bias(p).float())
        k = ws[0].shape[0]
        self.shapes = [w.shape[1] for w in ws]
        self.mean_w = torch.block_diag(*[w.T for w in ws])  # channel means of the inputs -> of the conv outputs
        self.w, self.b = torch.cat([w.flatten() for w in ws]), torch.cat(bs)
        self.rows = torch.cat([torch.arange(k).repeat_interleave(c) + i * k for i, c in enumerate(self.shapes)])
        self.rows = self.rows.to(self.w.device)
        self.se_ins = _se_affine([layer.se_block for layer in ins])
        self.inp = [_cl(layer.in_conv) for layer in inp]
        self.se_inp = _se_affine([layer.se_block for layer in inp])

    def forward(self, x: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """`[c2, c3, c4, c5]` -> (`cat([up(p5, 8), up(p4, 4), up(p3, 2), p2])` unscaled, its scales `[N, C]`)."""
        xs = x[::-1]
        s = _se_scale(torch.addmm(self.b, _means(xs), self.mean_w), self.se_ins)  # [N, 4 k]
        ws, bs = (self.w * s[:, self.rows]).half(), (self.b * s).half()
        k = bs.shape[1] // 4
        ys: list[torch.Tensor] = []  # in5, out4, out3, out2
        off = 0
        for j, c in enumerate(xs):
            res = _up(ys[-1], 2) if ys else None
            n, ci, h, wd = c.shape
            y = torch.empty((n, k, h, wd), dtype=c.dtype, device=c.device, memory_format=_CL)
            for i in range(n):
                wi, bi = ws[i, off : off + k * ci].view(k, ci, 1, 1), bs[i, j * k : (j + 1) * k]
                r = None if res is None else res[i : i + 1]
                conv_ops.conv_fused_into(c[i : i + 1], wi, bi, r, (0, 0), (1, 1), 0, y[i : i + 1])
            ys.append(y)
            off += k * ci
        res = None  # frees the last upsampled residual
        y = ys[-1]
        n, _, h, wd = y.shape
        q = self.inp[0].shape[0]
        out = torch.empty((n, 4 * q, h, wd), dtype=y.dtype, device=y.device, memory_format=_CL)
        conv = conv_ops.conv_fused
        ps = [conv(t, wc, None, None, (1, 1), (1, 1), 0) for t, wc in zip(ys[:-1], self.inp[:-1], strict=True)]
        ps.append(conv_ops.conv_fused_into(ys[-1], self.inp[-1], None, None, (1, 1), (1, 1), 0, out[:, 3 * q :]))
        s = _se_scale(_means(ps), self.se_inp)
        for i, p in enumerate(ps[:3]):
            _up(p, 8 >> i, out[:, i * q : (i + 1) * q])
        return out, s


def _shuffle2(g: torch.Tensor, k: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """`[N, (i, j, k), h, w]` channels-last (a 2 x 2 stride-2 transposed conv as a GEMM) -> `[N, k, 2h, 2w]`."""
    n, _, h, w = g.shape
    if out is None:
        out = torch.empty((n, k, 2 * h, 2 * w), dtype=g.dtype, device=g.device, memory_format=_CL)
    out.permute(0, 2, 3, 1).view(n, h, 2, w, 2, k).copy_(g.permute(0, 2, 3, 1).view(n, h, w, 2, 2, k).transpose(2, 3))
    return out


def _convt_gemm(convt: torch.nn.ConvTranspose2d, bn: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """A 2 x 2 stride-2 `ConvTranspose2d` (+ eval BatchNorm) as 1 x 1 conv weights `[(i, j, k), C, 1, 1]` and bias."""
    s, t = _bn_scale_shift(bn, convt.weight)
    w = convt.weight.float() * s.view(1, -1, 1, 1)  # [C, k, i, j]
    b = cast("torch.Tensor", convt.bias).float() * s + t
    c, k = w.shape[:2]
    return w.permute(2, 3, 1, 0).reshape(4 * k, c, 1, 1).half().contiguous(), b.repeat(4).half()


class _FvmDBHead(torch.nn.Module):
    """A `DBHead` on fvm_conv, channels-last.

    The BatchNorms are folded and the 2 x 2 stride-2 transposed convs run as GEMMs (+ pixel-shuffle copy for `f`).
    Without the local refinement (mobile) `f` is never built: the shrink logits come from `conv2`'s GEMM output in one
    GEMM with the 4 phases of `conv3` (block diagonal), and the sigmoid writes them shuffled 4 x 4. The server's
    local 3 x 3 refinement over `[shrink, up(f)]` runs at `f`'s resolution: the shrink map stays split in its four
    2 x 2 phases (the conv3 GEMM's output), and each output phase is a 2 x 2 conv over `[f, shrink phases]` (the
    3 x 3 taps that hit the same source pixel summed), so one 2 x 2 conv with 4 x the channels replaces the
    full-resolution 3 x 3 conv (2.25 x fewer products, no upsampled copy).
    """

    rows = 128  # fixed: `f` rows per strip of the local refinement (fp16 544 x 960 f: 5 strips, ~63 MB per strip)

    @torch.no_grad()
    def __init__(self, head: DBHead) -> None:
        super().__init__()
        br = head.binarize
        s, t = _bn_scale_shift(br.conv_bn1, br.conv1.weight)
        b1 = br.conv1.bias.float() if br.conv1.bias is not None else torch.zeros((), device=s.device)
        self.w1 = (br.conv1.weight.float() * s.view(-1, 1, 1, 1)).contiguous(memory_format=_CL)  # float32
        self.conv1 = (self.w1.half(), (b1 * s + t).half())
        self.conv2 = _convt_gemm(br.conv2, br.conv_bn2)
        w3 = br.conv3.weight.float()  # [q, 1, 2, 2]
        w3, b3 = w3.permute(0, 2, 3, 1).reshape(w3.shape[0], 4), cast("torch.Tensor", br.conv3.bias).float()
        self.local = None
        if not head.local:  # [(i, j, q), (i, j, c, d)]: conv2 phase (i, j), conv3 phase (c, d)
            self.conv3 = (torch.block_diag(*[w3] * 4).half(), b3.repeat(16).half())
            self.tail = (br.conv3.weight.half().contiguous(), b3.half())  # ocr_levels.db_head's
            return
        self.conv3 = (w3.half(), b3.half())
        last3 = head.last_3
        s, t = _bn_scale_shift(last3.bn, last3.conv.weight)
        w = last3.conv.weight.float() * s.view(-1, 1, 1, 1)  # [q, 1 + q, 3, 3]: input 0 the shrink map, then up(f)
        q = w.shape[0]
        wp = w.new_zeros(4 * q, q + 4 + (-(q + 4)) % 8, 2, 2)  # [(phase, q), (f, shrink phases, 0), 2, 2]
        for a, b, u, v in itertools.product((0, 1), (0, 1), (-1, 0, 1), (-1, 0, 1)):
            # output pixel (2i + a, 2j + b), tap (u, v): full-res row 2i + a + u = f row i + (a + u) // 2, phase
            # (a + u) % 2; the 2 x 2 conv (padding 1) at output row i + a reads f rows i + a - 1 + dr
            dr, dc = (a + u) // 2 + 1 - a, (b + v) // 2 + 1 - b
            o = slice((2 * a + b) * q, (2 * a + b + 1) * q)
            wp[o, :q, dr, dc] += w[:, 1:, u + 1, v + 1]
            wp[o, q + 2 * ((a + u) % 2) + (b + v) % 2, dr, dc] += w[:, 0, u + 1, v + 1]
        self.local = (wp.half().contiguous(memory_format=_CL), t.repeat(4).half())
        w1 = torch.block_diag(*[head.last_1.weight.float().view(-1, 1)] * 4)  # [(phase, q), 4]
        self.last1 = (w1.half(), cast("torch.Tensor", head.last_1.bias).float().repeat(4).half())

    def forward(self, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """The probability map; `x` may come with per-image input-channel scales `[N, C]` (`_FvmRSEFPN`)."""
        if isinstance(x, tuple):
            x, s = x
            n, _, h, w = x.shape
            h1 = torch.empty((n, self.w1.shape[0], h, w), dtype=x.dtype, device=x.device, memory_format=_CL)
            for i in range(n):
                wi = (self.w1 * s[i].view(1, -1, 1, 1)).half()
                conv_ops.conv_fused_into(x[i : i + 1], wi, self.conv1[1], None, (1, 1), (1, 1), 1, h1[i : i + 1])
        else:
            h1 = conv_ops.conv_fused(x, *self.conv1, None, (1, 1), (1, 1), 1)
        if self.local is None and (out := ocr_levels.db_head(h1, *self.conv2, *self.tail)) is not None:
            return out  # conv2 + relu, conv3 + sigmoid in one launch
        g = conv_ops.conv_fused(h1, *self.conv2, None, (0, 0), (1, 1), 1)
        del h1
        n, q4, h, w = g.shape
        q = q4 // 4
        if self.local is None:
            z = torch.addmm(self.conv3[1], g.permute(0, 2, 3, 1).reshape(-1, q4), self.conv3[0])
            out = torch.empty((n, 1, 4 * h, 4 * w), dtype=g.dtype, device=g.device)
            ov = out.view(n, h, 2, 2, w, 2, 2)  # row 4y + 2i + c, column 4x + 2j + d
            torch.sigmoid(z.view(n, h, w, 2, 2, 2, 2).permute(0, 1, 3, 5, 2, 4, 6), out=ov)
            return out
        wl, bl = self.local
        buf = torch.empty((n, wl.shape[1], 2 * h, 2 * w), dtype=g.dtype, device=g.device, memory_format=_CL)
        f = _shuffle2(g, q, buf[:, :q])
        del g
        h, w = 2 * h, 2 * w
        w3, b3 = self.conv3
        z = torch.addmm(b3, f.permute(0, 2, 3, 1).reshape(-1, q), w3)  # shrink logits by 2 x 2 phase
        buf[:, q : q + 4].permute(0, 2, 3, 1).copy_(z.view(n, h, w, 4)).sigmoid_()
        del z
        buf[:, q + 4 :].zero_()  # the channels padded to 8 (zero weights; no NaN from uninitialised memory)
        pl = torch.empty((n, h + 1, w + 1, 4), dtype=buf.dtype, device=buf.device)  # last_1 logits, output row i + a
        w1, b1 = self.last1
        for start in range(0, h, self.rows):
            end = min(start + self.rows, h)
            top = max(0, start - 1)
            y = conv_ops.conv_fused(buf[:, :, top : min(end + 1, h)], wl, bl, None, (1, 1), (1, 1), 1)
            p = torch.addmm(b1, y.permute(0, 2, 3, 1).reshape(-1, y.shape[1]), w1).view(n, -1, w + 1, 4)
            pl[:, start : end + 1] = p[:, start - top : end + 1 - top]
        out = torch.empty((n, 1, 2 * h, 2 * w), dtype=buf.dtype, device=buf.device)
        ov = out.view(n, h, 2, w, 2)
        for a, b in itertools.product((0, 1), (0, 1)):
            torch.sigmoid(pl[:, a : a + h, b : b + w, 2 * a + b], out=ov[:, :, a, :, b])
            ov[:, :, a, :, b].add_(buf[:, q + 2 * a + b]).mul_(0.5)
        return out


def _pad_classes(head: CTCHead) -> None:
    """Pad the CTC classifier to a multiple of 8 classes: zero weights and a -inf bias (zero probability, never best).

    `softmax_best` of the padded logits is that of the unpadded ones; cuBLAS takes its 16-byte aligned fp16 GEMM
    instead of the align1 one (Orin, 2016 x 120 -> 18385 classes: 4.3 -> 2.5 ms per line batch).
    """
    fc = head.fc
    k = fc.out_features
    if k % 8 == 0:
        return
    pad = torch.nn.Linear(fc.in_features, k + -k % 8, device=fc.weight.device, dtype=fc.weight.dtype)
    with torch.no_grad():
        pad.weight.zero_()
        pad.weight[:k] = fc.weight
        pad.bias.fill_(float("-inf"))
        pad.bias[:k] = fc.bias
    head.fc = pad


class Kernels(Portable):
    """Run the convolution blocks with fused CUDA kernels; the mobile networks' affine blocks folded (`fold_affine`).

    In float16 the mobile networks' rep layers run on fvm_conv (`_FvmRep`), the server networks' ConvBN layers and HGNet
    blocks too (`_FvmConvBN`, `_FvmHGBlock`; 1080p page: 183 -> 126 ms).
    """

    module = Runner.module
    _det_channels_last = False

    def __init__(self, ctx: Context) -> None:
        """Prepare the convolution blocks for inference."""
        super().__init__(ctx)
        if ctx.params.server:
            if self.dtype == torch.float16 and ctx.device.type == "cuda":
                fvm_conv.load(ctx.device)
                fvm_conv_bns(self.det)
                fvm_conv_bns(self.rec)
                det, rec = cast("Detector", self.det), cast("Recognizer", self.rec)
                det_bb, rec_bb = cast("PPHGNetV2B4", det.backbone), cast("PPHGNetV2B4", rec.backbone)
                det_bb.stem.max_pool = rec_bb.stem.max_pool = _fvm_same_max_pool2
                rec_bb.pool = _fvm_rec_pool
                det.neck = _FvmLKPAN(cast("LKPAN", det.neck))  # ty: ignore[invalid-assignment] - same call signature
                det.head = _FvmDBHead(det.head)  # ty: ignore[invalid-assignment]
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
                det = cast("Detector", self.det)
                bb = cast("PPLCNetV3", det.backbone)
                bb.conv1 = _ConvBNCL(bb.conv1)  # ty: ignore[invalid-assignment] - same call signature
                self._det_channels_last = True  # pages in the stem's layout (`_det_input`)
                det.neck = _FvmRSEFPN(cast("RSEFPN", det.neck), bb.layer_list)  # ty: ignore[invalid-assignment]
                bb.layer_list = torch.nn.ModuleList(torch.nn.Identity() for _ in bb.layer_list)
                det.head = _FvmDBHead(det.head)  # ty: ignore[invalid-assignment]
        self.det_graphs = SmallShapeGraphs(super()._detect, pixels=_DETECTOR_GRAPH_PIXELS)
        rec_head = cast("Recognizer", self.rec).head
        rec_head.logits = True  # the softmax and the greedy step in one pass (`_ctc_best`)
        if self.dtype == torch.float16 and ctx.device.type == "cuda":
            _pad_classes(rec_head)
        self.rec_graphs = SmallShapeGraphs(super()._recognise, pixels=2**22)

    _levels = staticmethod(ocr_levels.levels)
    _crop_quads = staticmethod(_crop.crop_quads_kernel)
    _labels = staticmethod(ocr_levels.min_labels)

    def _rec_lines(self, lines: list[torch.Tensor], widths: list[int], width: int) -> torch.Tensor:
        return ocr_levels.rec_lines(lines, widths, width, self.dtype)  # float16 lines: no cast pass per batch

    def _det_input(self, bgr: torch.Tensor) -> torch.Tensor:
        return det_page(bgr, self.dtype, channels_last=self._det_channels_last)

    def _detect(self, x: torch.Tensor) -> torch.Tensor:
        return self.det_graphs(x)

    def _recognise(self, x: torch.Tensor) -> torch.Tensor:
        return self.rec_graphs(x)

    def _ctc_best(self, out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return ocr_levels.softmax_best(out)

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
