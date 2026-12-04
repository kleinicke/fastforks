"""RTMPose runners: person crops -> SimCC logits -> keypoints in the image (mmpose `inference_topdown`).

Per person box (`x0, y0, x1, y1`):

- crop (`fastforks.shared.topdown`, `GetBBoxCenterScale` + `TopdownAffine`): the box centre, its size x 1.25 with
  the shorter side widened to the network's aspect (3 : 4; hand, face and animal models 1 : 1), sampled bilinearly
  the way OpenCV `warpAffine` does and rounded to uint8; RGB normalised with the mmpose means / stds in 0..255
- decode (`SimCCLabel.decode`, no softmax): argmax of each x / y logit vector, divided by the 2 bins per pixel;
  keypoint score = the smaller of the two maxima; mapped back with `p / (w, h) * size + centre - size / 2`
- `flip_test` (option, off by default as in rtmlib; mmpose's COCO AP protocol turns it on): the logits of the
  mirrored crop, left / right keypoints swapped and the x logits reversed, averaged with the plain ones
- `scores`: the mean keypoint score (the reference gives none)

The reference marks keypoints whose score is <= 0 with -1 before mapping them back; here they keep their argmax: the
score says they were not found.
"""

from __future__ import annotations

import copy
import weakref
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import NUMPY_ARRAYS, empty_bytes, latin1_encode
from fastforks._core.half import fp16_accumulate
from fastforks._core.patch import override
from fastforks._optimize import conv_ops, ops, optimize
from fastforks.kernels import pose_warp
from fastforks.pose._runner import BUCKETS, Forward, Runner, TopDown, in_buckets
from fastforks.shared import mlx_wrap, precise_conv
from fastforks.shared.cspnext import Attention, fold_bn
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.topdown import FLIP, MEAN, STD, crop, crop_boxes, fixed

from .net import RTMPose, Trunk
from .params import SPLIT, Params

if TYPE_CHECKING:
    from fastforks.pose._runner import Context


def decode(sx: torch.Tensor, sy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(crop coordinates `[P, K, 2]` x, y in network input pixels, scores `[P, K]`) of float32 SimCC logits."""
    vx, ix = sx.max(-1)
    vy, iy = sy.max(-1)
    return torch.stack([ix, iy], -1).float() / SPLIT, torch.minimum(vx, vy)


class Portable(TopDown):
    """Plain PyTorch: crops on the device, float16 network on CUDA, float32 decode."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network with the checkpoint (BatchNorm folded) on the device."""
        super().__init__(ctx)
        a: Params = ctx.params
        net = RTMPose(a)
        net.load_state_dict(fold_bn(ctx.state_dict(key="state_dict", strip="", extra=extra())))
        self.net = net.eval().to(ctx.device, ctx.torch_dtype)
        # RTMW's SimCC peaks move beyond its golden bounds when the initial weights are channels-last.
        if ctx.device.type == "cuda" and ctx.dtype == "float16" and not a.neck:
            # channels-last weights: cuDNN's fp16 kernels skip the NCHW<->NHWC conversion around each conv
            # (dwpose-l, 15 people at 1080p 14.9 -> 13.8 ms, 374 -> 215 MB, RTX 5060 Ti, Windows); fp32 stays NCHW
            self.net.to(memory_format=torch.channels_last)
        self.mean = torch.tensor(MEAN, device=ctx.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=ctx.device).view(1, 3, 1, 1)
        self.flip = torch.tensor(FLIP[ctx.variant.output_info["label_set"]], device=ctx.device)
        self.net_size = torch.tensor([a.width, a.height], device=ctx.device, dtype=torch.float32)
        if ctx.device.type == "mps":  # MPS reduces over two axes ~30x slower than over one (same result)
            for m in self.net.modules():
                if isinstance(m, Attention):
                    override(m, _attention_mps)

    def logits(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """float32 SimCC logits (x `[P, K, 2 w]`, y `[P, K, 2 h]`) of crops `[P, 3, h, w]` in 0..255."""
        x = ((crops - self.mean) / self.std).to(self.ctx.torch_dtype)
        if not self.ctx.params.flip_test:
            sx, sy = self.net(x)
            return sx.float(), sy.float()
        p = x.shape[0]
        sx, sy = (t.float() for t in self.net(torch.cat([x, x.flip(-1)])))
        fx = sx[p:].index_select(1, self.flip).flip(-1)
        fy = sy[p:].index_select(1, self.flip)
        return (sx[:p] + fx) * 0.5, (sy[:p] + fy) * 0.5

    def regions(self, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Crop centres and sizes of the person boxes."""
        return crop_boxes(boxes, self.ctx.params.height, self.ctx.params.width)

    def crops(self, image: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        """Crops in 0..255 at the network size."""
        return crop(image, centre, size, self.ctx.params.height, self.ctx.params.width)

    def people(self, crops: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> dict[str, torch.Tensor]:
        """SimCC decoding, mapped back to the input."""
        coords, score = decode(*self.logits(crops))
        kp = coords * (size / self.net_size)[:, None] + (centre - size * 0.5)[:, None]
        return {"keypoints": kp, "keypoint_scores": score, "scores": score.mean(1)}

    def module(self) -> torch.nn.Module:
        """The network: crops `[B, 3, h, w]` RGB in [0, 1] at the network size -> SimCC logits (x, y)."""

        def fn(_net: Any, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN401 - the network
            return self.logits(crops * 255)

        return Forward(self.net, fn, output_names=("simcc_x", "simcc_y"))


class Kernels(Portable):
    """CUDA: an optimized backbone, an fp16 head and CUDA graphs.

    The CSPNeXt backbone (RTMW: with its neck) runs through `fastforks._optimize` (fused conv + SiLU / residual /
    concat kernels, fp16, channels-last), the SimCC head in fp16 with fp16-accumulating GEMMs, and the crops ->
    logits -> argmax path as one CUDA graph per person bucket (`BUCKETS`, zero crops pad a batch up). Cropping and the
    mapping back run eagerly.
    """

    def __init__(self, ctx: Context) -> None:
        """The portable network, then the optimized backbone and the fp16 head."""
        super().__init__(ctx)
        net = self.net.float()
        trunk = Trunk(net.backbone, net.neck)
        self.backbone = optimize(copy.deepcopy(trunk), mode="kernels", device=ctx.device, family="cnn")
        if ctx.params.conv_accumulation_channels:
            fused = FUSED_PRECISE and precise_conv.available(ctx.device)
            _precise_backbone(self.backbone, ctx.params.conv_accumulation_channels, fused=fused)
        self.head = net.head.half()
        if PAD_HEAD:
            _pad_head(self.head)
        del net.backbone  # the optimized copy replaces it
        net.neck = None
        a: Params = ctx.params
        self.graphs = SmallShapeGraphs(self._decoded, pixels=BUCKETS[-1] * a.height * a.width)

    def _decoded(self, crops: torch.Tensor) -> torch.Tensor:
        """`[P, K, 3]` float32 (x, y in network input pixels, score) of crops `[P, 3, h, w]` in 0..255."""
        x = (crops - self.mean) / self.std
        if self.ctx.params.flip_test:
            x = torch.cat([x, x.flip(-1)])
        with fp16_accumulate():
            sx, sy = (t.float() for t in self.head(self.backbone.forward_native(x)))
        if self.ctx.params.flip_test:
            p = crops.shape[0]
            sx = (sx[:p] + sx[p:].index_select(1, self.flip).flip(-1)) * 0.5
            sy = (sy[:p] + sy[p:].index_select(1, self.flip)) * 0.5
        coords, score = decode(sx, sy)
        return torch.cat([coords, score[..., None]], -1)

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self.graphs.release()

    def crops(self, image: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        """Crops in 0..255 at the network size (one CUDA kernel)."""
        return pose_warp.crop(image, centre, size, self.ctx.params.height, self.ctx.params.width)

    def people(self, crops: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> dict[str, torch.Tensor]:
        """The graphed network and decoding per person bucket, mapped back to the input."""
        out = in_buckets(self.graphs, crops)
        kp = out[..., :2] * (size / self.net_size)[:, None] + (centre - size * 0.5)[:, None]
        score = out[..., 2]
        return {"keypoints": kp, "keypoint_scores": score, "scores": score.mean(1)}

    def module(self) -> torch.nn.Module:
        """The optimized network: crops `[B, 3, h, w]` RGB in [0, 1] at the network size -> SimCC logits (x, y)."""

        def fn(_net: Any, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN401 - the network
            x = (crops * 255 - self.mean) / self.std
            with fp16_accumulate():
                sx, sy = self.head(self.backbone.forward_native(x))
            return sx.float(), sy.float()

        return Forward(self.net, fn)


class MetalKernels(Portable):
    """Apple MPS: the portable runner with the crops as one Metal kernel (`pose_metal.warp_crop`, the pixels of `crop`).

    The crop's gathers and blends are ~20 small ops per call on MPS; the network stays the portable one (MPS
    convolutions are compute bound; fp16 is not faster there).
    """

    module = Runner.module  # the Metal kernel is not exportable

    def __init__(self, ctx: Context) -> None:
        """The portable network; the Metal library."""
        super().__init__(ctx)
        from fastforks.kernels import pose_metal  # noqa: PLC0415 - needs the kernel library

        self.lib = pose_metal.load(ctx.device)

    def crops(self, image: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        """Crops in 0..255 at the network size (one Metal kernel)."""
        from fastforks.kernels import pose_metal  # noqa: PLC0415 - loaded in __init__

        a: Params = self.ctx.params
        s = size[:, 0] / a.width  # as `crop`
        x = fixed(centre[:, 0] - s * (a.width / 2), s, a.width)
        y = fixed(centre[:, 1] - s * (a.height / 2), s, a.height)
        return pose_metal.warp_crop(self.lib, image, x, y)


FUSED_PRECISE = False  # fixed: implementation switch, not an architecture constant
"""Wide convs on `pad_conv`'s fp32-accumulating fused conv (bias / residual / activation in the epilogue, one rounding)
instead of a cuDNN conv + a bias / activation pass: RTMW-X 1080p conv sum 22.5 -> 17.8 ms
(results/kgap_trt/rtmw_f32conv). Off until the `pad_conv` binary with these activations is published."""

# id(bias) -> (ref, ones, float32 bias)
_SHIFTS: dict[int, tuple[weakref.ref[torch.Tensor], torch.Tensor, torch.Tensor]] = {}


def _precise_conv(  # noqa: PLR0913, PLR0917 - fused kernel signature
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    residual: torch.Tensor | None,
    padding: tuple[int, int] | list[int],
    stride: tuple[int, int] | list[int],
    act: int,
    cfg: int = -1,
    *,
    channels: int,
    fused: bool = False,
) -> torch.Tensor:
    """Wide half-input convolutions with cuDNN (float32) accumulation, then the half residual add and activation.

    The half activations equal float32 ones rounded to half for every half input; the earlier float32 round trip
    cost 24 ms of 86 per 30-crop backbone pass (Windows, RTX 5060 Ti) for the same golden error.
    """
    if w.shape[1] < channels:
        return conv_ops.conv_fused(x, w, b, residual, padding, stride, act, cfg)
    if fused:  # `FUSED_PRECISE` with a `pad_conv` binary
        return precise_conv.conv(x, w, b, residual, padding, stride, act)
    if residual is None and b is not None and w.shape[0] % 8 == 0:
        # bias and activation in one pass over the float32-accumulated conv output (one rounding to half)
        shift = _SHIFTS.get(id(b))
        if shift is None or shift[0]() is not b:
            shift = _SHIFTS[id(b)] = (weakref.ref(b), torch.ones_like(b, dtype=torch.float32), b.float())
        y = F.conv2d(x, w, None, stride, padding).contiguous(memory_format=torch.channels_last)
        return conv_ops.affine_act(y, shift[1], shift[2], act)
    y = F.conv2d(x, w, b, stride, padding)
    if residual is not None:
        y = y.add_(residual)
    return conv_ops._ACTS[act](y).contiguous(memory_format=torch.channels_last)  # noqa: SLF001 - shared fused-op activation codes


def _precise_backbone(backbone: torch.nn.Module, channels: int, *, fused: bool = False) -> None:
    """Apply the measured RTMW-X384 recipe before CUDA graph capture.

    Half accumulation moved confident wrist/elbow peaks by >100 px. Wide cuDNN convolutions and the
    float-accumulating depthwise kernel reduce golden p99 to 2.92 px without changing weights or preprocessing.
    """
    for module in backbone.modules():
        if isinstance(module, torch.fx.GraphModule):
            for node in module.graph.nodes:
                if node.op == "call_function" and node.target is ops.conv_fused:
                    node.target = _precise_conv
                    node.kwargs = {**node.kwargs, "channels": channels, "fused": fused}
                if node.op == "call_function" and node.target is ops.dwconv2:
                    node.target = ops.dwconv
            module.recompile()


PAD_HEAD = True  # fixed: implementation switch, not an architecture constant
"""The fp16 head's 7 x 7 keypoint-map convs with channels-last weights, output channels zero-padded to a multiple of 8
and sliced back: cuDNN's NHWC tensor-core kernels instead of its indexed fallback for 17 / 26 / 106 / 133 maps plus a
layout transform (rtmw-l 1080p 8.33 -> 7.4 ms; results/kgap_trt/rtmw_head)."""


def _pad_head(head: torch.nn.Module) -> None:
    """The head's keypoint-map convs (output channels not a multiple of 8): channels-last weights zero-padded to one.

    The parameters stay views of the padded weights. RTMW's `conv_dec` (320 / 256 channels) keeps its NCHW weights:
    channels-last moved its cuDNN algorithm and an rtmw-l golden keypoint past the p99 bound.
    """
    for m in head.modules():
        if not isinstance(m, torch.nn.Conv2d) or m.out_channels % 8 == 0:
            continue
        k = m.out_channels
        w = F.pad(m.weight.detach(), (0, 0, 0, 0, 0, 0, 0, -k % 8)).contiguous(memory_format=torch.channels_last)
        m.register_buffer("padded_weight", w, persistent=False)
        m.weight = torch.nn.Parameter(w[:k], requires_grad=False)  # same storage: no second copy
        if m.bias is not None:
            b = F.pad(m.bias.detach(), (0, -k % 8))
            m.register_buffer("padded_bias", b, persistent=False)
            m.bias = torch.nn.Parameter(b[:k], requires_grad=False)
        override(m, _padded_conv)


def _padded_conv(self: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """The conv on the padded weights, sliced back to its output channels."""
    bias = self.get_buffer("padded_bias") if self.bias is not None else None
    y = self._conv_forward(x, self.get_buffer("padded_weight"), bias)
    return y if y.shape[1] == self.out_channels else y[:, : self.out_channels]


def _attention_mps(self: Attention, x: torch.Tensor) -> torch.Tensor:
    """`Attention.forward` with the spatial mean over one flattened axis (MPS: `mean((2, 3))` is ~30x slower)."""
    return x * F.hardsigmoid(self.fc(x.flatten(2).mean(-1)[..., None, None]))


def extra() -> dict[tuple[str, str], object]:
    """What the mmpose checkpoints pickle besides tensors: the meta's numpy arrays and their byte strings."""
    return {**NUMPY_ARRAYS, ("_codecs", "encode"): latin1_encode, ("__builtin__", "bytes"): empty_bytes}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "kernels_mps": MetalKernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
# The SimCC head runs as a float32 graph: its 1D-bin argmax flips half-pixel bins on float16 logits (face6-s
# keypoints mean 0.065 px vs tol 0.061 with a float16 head).
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(
        Portable,
        attrs=(),
        methods=("net.features", "net.head.forward"),
        fp32_methods=("net.head.forward",),
        prune=True,
    )
}
