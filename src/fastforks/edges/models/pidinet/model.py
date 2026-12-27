"""PiDiNet runners: weights -> network and the portable forward pass.

Inference as controlnet_aux's `PidiNetDetector` (ComfyUI's "PiDiNet Soft-Edge Lines"): the image resized to the
detect size (`edges._runner.to_detect`), BGR, divided by 255; the fused (last) sigmoid map; `apply_filter` thresholds at
0.5 and `safe` quantizes as upstream's `safe_step` (3 levels); then resized to the input size (bilinear). Upstream's
`scribble` mode is not ported.

`portable`: the pixel-difference convolutions converted to plain 3x3 / 5x5 depthwise convolutions at load
(`PDCBlock_converted`, the authors' re-parameterization; the same function), fp32 or fp16 (channels-last on CUDA).
`kernels` (fp16 CUDA): channels zero-padded to multiples of 8 (60 -> 64, 120 -> 128, 240 -> 256), each depthwise conv
and its ReLU one `fvm_conv` dwconv, each 1x1 conv with its residual add in the epilogue (`conv_fused`), the attention
applied to the 1-channel MapReduce output instead of the 24-channel map (network at 512 x 896 11.69 -> 8.20 ms,
RTX 5060 Ti).

`portable_mlx` / `kernels_mlx`: the hand-written MLX network (`mlx_net`); `FASTFORKS_MLX_GRAPH=1` builds the graph
translation of `portable` (`GRAPH_RUNNERS`) instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.layout import conv_layout
from fastforks._optimize import conv_ops
from fastforks.edges._runner import Forward, Runner, safe_step, to_detect, to_detect_cuda, to_input
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import TunableImageStage

from .net import PiDiNet, nets
from .net.pidinet import CDCM, CSAM, MapReduce
from .params import Params

if TYPE_CHECKING:
    from fastforks.edges._runner import Context

CONFIG = "carv4"  # fixed: controlnet_aux `pidinet()`: 60 channels, dilation 24, spatial attention
_AD = [3, 0, 1, 6, 4, 2, 7, 8, 5]  # the angular difference's clockwise neighbour of each tap


def _vanilla(op: str, w: torch.Tensor) -> torch.Tensor:
    """A pixel-difference kernel as the plain kernel of the same function (`createConvFunc`, dilation 1)."""
    if op == "cv":
        return w
    if op == "cd":  # conv(x, w) - conv(x, sum(w)) at the centre tap
        w = w.clone()
        w[:, :, 1, 1] -= w.sum((2, 3))
        return w
    flat = w.flatten(2)
    if op == "ad":
        return (flat - flat[:, :, _AD]).view_as(w)
    out = w.new_zeros(*w.shape[:2], 25)  # rd: the 5x5 radial difference
    out[:, :, [0, 2, 4, 10, 14, 20, 22, 24]] = flat[:, :, 1:]
    out[:, :, [6, 7, 8, 11, 13, 16, 17, 18]] = -flat[:, :, 1:]
    return out.view(*w.shape[:2], 5, 5)


def convert(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """controlnet_aux's checkpoint (PDC kernels, `module.` stripped) -> the `convert=True` network's state dict."""
    sd = dict(sd)
    ops = [nets[CONFIG][f"layer{i}"] for i in range(16)]
    blocks = [f"block{s}_{j}" for s, n in ((1, 3), (2, 4), (3, 4), (4, 4)) for j in range(1, n + 1)]
    names = ["init_block.weight"] + [f"{b}.conv1.weight" for b in blocks]
    for op, name in zip(ops, names, strict=True):
        sd[name] = _vanilla(op, sd[name])
    return sd


class Portable(TunableImageStage[torch.Tensor], Runner):
    """The converted network in plain PyTorch, float32 or float16 (channels-last on CUDA)."""

    _detect = staticmethod(to_detect)
    Params = Params
    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network (`convert=True`) from the PDC checkpoint."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        net = PiDiNet(60, [nets[CONFIG][f"layer{i}"] for i in range(16)], dil=24, sa=True, convert=True)
        net.load_state_dict(convert(ctx.state_dict(key="state_dict")))
        fmt = conv_layout(ctx.device)
        self.cl = fmt is torch.channels_last
        self.net = net.eval().to(ctx.device, self.dtype).to(memory_format=fmt)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Soft edge map `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        x = self._detect(image, self.ctx.params.short_side).flip(1) / 255  # upstream feeds BGR
        return {"edges": to_input(self._net(x.to(self.dtype)), image)}

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        edge = self._edge(x)[:, 0].float()
        if self.ctx.params.apply_filter:
            edge = (edge > 0.5).float()  # noqa: PLR2004 - upstream's threshold
        if self.ctx.params.safe:
            edge = safe_step(edge)
        return edge

    def _edge(self, x: torch.Tensor) -> torch.Tensor:
        """The fused sigmoid map `[B, 1, H, W]` of the BGR input `x` in [0, 1]."""
        return self.net(x.contiguous(memory_format=torch.channels_last) if self.cl else x)[-1]

    def module(self) -> torch.nn.Module:
        """The network with its pre- and post-processing: `[B, 3, H, W]` in `[0, 1]` -> edges `[B, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image)["edges"])


_CL = torch.channels_last


def _pad(w: torch.Tensor, *sizes: int) -> torch.Tensor:
    """`w` zero-padded to `sizes` in its leading dimensions (channels-last if 4-D)."""
    out = w.new_zeros(*sizes, *w.shape[len(sizes) :])
    out[tuple(slice(n) for n in w.shape[: len(sizes)])] = w
    return out.contiguous(memory_format=_CL) if out.dim() == 4 else out  # noqa: PLR2004 - conv weights


def _up8(c: int) -> int:
    return -(-c // 8) * 8


class _Net:
    """PiDiNet's fused map on `fvm_conv` (fp16, channels padded to multiples of 8; the padding stays zero)."""

    def __init__(self, net: PiDiNet) -> None:
        """Padded copies of `net`'s weights."""
        assert isinstance(net.init_block, torch.nn.Conv2d)  # noqa: S101 - converted PiDiNet
        w = net.init_block.weight
        self.init = (_pad(w, _up8(w.shape[0]), 8), cast("tuple[int, int]", net.init_block.padding))
        self.blocks = []
        for name in ("block1_1", "block1_2", "block1_3", *(f"block{s}_{j}" for s in (2, 3, 4) for j in range(1, 5))):
            b = getattr(net, name)
            ci, co = _up8(b.conv1.weight.shape[0]), _up8(b.conv2.weight.shape[0])
            dw = conv_ops.rsc(_pad(b.conv1.weight, ci))
            sc = (_pad(b.shortcut.weight, co, ci), _pad(b.shortcut.bias, co)) if b.stride > 1 else None
            self.blocks.append((dw, b.conv1.padding, _pad(b.conv2.weight, co, ci), sc))
        self.branches = []
        for cd, sa, mr in zip(net.dilations, net.attentions, net.conv_reduces, strict=True):
            assert isinstance(cd, CDCM)  # noqa: S101 - dilation and attention enabled
            assert isinstance(sa, CSAM)  # noqa: S101
            assert isinstance(mr, MapReduce)  # noqa: S101
            assert mr.conv.bias is not None  # noqa: S101
            w1 = cd.conv1.weight
            dil = [
                (c.weight.contiguous(memory_format=_CL), cast("tuple[int, int]", c.padding), c.dilation)
                for c in (cd.conv2_1, cd.conv2_2, cd.conv2_3, cd.conv2_4)
            ]
            self.branches.append(
                (_pad(w1, w1.shape[0], _up8(w1.shape[1])), cd.conv1.bias, dil, sa, mr.conv.weight, mr.conv.bias)
            )
        self.classifier = net.classifier

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The fused sigmoid map `[B, 1, H, W]` of the fp16 BGR input `x` in [0, 1]."""
        size = x.shape[2:]
        x = conv_ops.conv_fused(conv_ops.input_nhwc8(x), self.init[0], None, None, self.init[1], (1, 1), 0)
        feats = []
        for dw, pad, w2, sc in self.blocks:
            if sc is not None:  # stride 2: max pool, 1x1 shortcut
                feats.append(x)
                x = conv_ops.maxpool(x, (2, 2), (2, 2), (0, 0))
            y = conv_ops.dwconv(x, dw, None, (1, 1), pad, conv_ops.RELU)
            res = x if sc is None else conv_ops.conv_fused(x, *sc, None, (0, 0), (1, 1), 0)
            x = conv_ops.conv_fused(y, w2, None, res, (0, 0), (1, 1), 0)
        feats.append(x)
        maps = []
        for xi, (w1, b1, dil, sa, weight, bias) in zip(feats, self.branches, strict=True):  # CDCM, CSAM, MapReduce
            h = conv_ops.conv_fused(F.relu(xi), w1, b1, None, (0, 0), (1, 1), 0)
            s = None
            for w, pad, by in dil:
                s = conv_ops.conv_fused(h, w, None, s, pad, (1, 1), 0, by)
            assert s is not None  # noqa: S101 - four branches
            att = torch.sigmoid(sa.conv2(sa.conv1(F.relu(s))))
            e = F.conv2d(s, weight).mul_(att).add_(bias.view(1, -1, 1, 1))  # reduce(s * att)
            maps.append(F.interpolate(e, size, mode="bilinear", align_corners=False))
        return torch.sigmoid(self.classifier(torch.cat(maps, 1)))


class Kernels(Portable):
    """Fused OpenCV-compatible edge preprocessing on CUDA; fp16 CUDA: the network on `fvm_conv` (`_Net`)."""

    module = Runner.module

    _detect = staticmethod(to_detect_cuda)

    def __init__(self, ctx: Context) -> None:
        """The network, and its `fvm_conv` form for fp16 CUDA."""
        super().__init__(ctx)
        with torch.no_grad():
            self.fast = _Net(self.net) if self.dtype == torch.float16 and self.cl else None

    def _edge(self, x: torch.Tensor) -> torch.Tensor:
        """`Portable._edge`, on `fvm_conv` for fp16 CUDA."""
        return super()._edge(x) if self.fast is None else self.fast(x)


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaces
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable), "kernels_mlx": mlx_wrap.port(Portable)}
