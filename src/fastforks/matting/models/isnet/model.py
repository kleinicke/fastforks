"""IS-Net runners: weights -> network and the portable / kernels forward passes.

Inference as upstream's `IS-Net/Inference.py`: the image resized to `size x size` (bilinear, no anti-aliasing; upstream
`F.upsample` on the uint8 tensor, so it truncates to 8 bits; here it stays float), normalised with mean 0.5 and std 1,
the first side output `d1` (sigmoid), resized back to the image size (bilinear) and min-max normalised.

`portable`: upstream's modules in plain PyTorch, fp32 or fp16; in fp16 each BatchNorm is folded into its conv (as in
U²-Net, unnormalised conv outputs can exceed the float16 range). `kernels`: fp16 channels-last; each conv ->
BatchNorm -> ReLU block (`REBNCONV`) is one cuDNN fp16-accumulate conv (`cudnn_hacc`), the BatchNorm folded into it,
with the bias and the ReLU in an fp32 epilogue (`shared.cnn_kernels`); where the card lists `torch_resize`, the input
resize, normalisation and layout change are one kernel and the resize back with its min-max two (same bits).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._core.preprocess import mean_std
from fastforks._optimize.cnn import replace_maxpool
from fastforks.matting._decoder import fold_residual_adds, fuse_resize_cat, tracer
from fastforks.matting._runner import Forward, Runner, scale
from fastforks.shared import mlx_wrap
from fastforks.shared.cnn_kernels import ACT, CL, conv_ep, conv_relu_add, fold_bn, fuse_narrow, prepare_generic
from fastforks.shared.cuda_graphs import TunableImageGraph

from .net import ISNetDIS
from .net.isnet import REBNCONV
from .params import Params

if TYPE_CHECKING:
    from fastforks.matting._runner import Context


def _cpu_net(ctx: Context, *, fold: bool) -> torch.nn.Module:
    net = ISNetDIS(3, 1)
    net.load_state_dict(ctx.state_dict())
    if fold:
        for m in net.modules():
            if isinstance(m, REBNCONV):
                fold_bn(m.conv_s1, m.bn_s1)
    return net.eval()


_TINY = 1e-8  # fixed: our floor of the normalisation divisors (constant image / map: not 0 / 0)


class _Matting(TunableImageGraph, Runner):
    """Resize, normalise, network (`d1`), resize back, min-max."""

    Params = Params
    net: torch.nn.Module
    dtype: torch.dtype

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)[0][0]

    def __call__(self, image: torch.Tensor, trimap: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Alpha `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        s = self.ctx.params.size
        x = F.interpolate(image, (s, s), mode="bilinear", align_corners=False)
        y = self._net(scale(x, self.ctx.io).to(self.dtype)).float()
        y = F.interpolate(y, image.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        lo, hi = y.amin((1, 2), keepdim=True), y.amax((1, 2), keepdim=True)
        return {"alpha": (y - lo) / (hi - lo).clamp_min(_TINY)}

    def module(self) -> torch.nn.Module:
        """The network with its pre- and post-processing: `[B, 3, H, W]` in `[0, 1]` -> alpha `[B, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image, None)["alpha"])


class Portable(_Matting):
    """Upstream's modules in plain PyTorch, float32 or float16."""

    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        self.net = _cpu_net(ctx, fold=self.dtype == torch.float16).to(ctx.device, self.dtype)
        if ctx.device.type == "cuda" and self.dtype == torch.float16:
            # channels-last weights: cuDNN's fp16 kernels skip the NCHW<->NHWC conversion around each conv
            # (1080p 32.9 -> 26.6 ms, peak 571 -> 506 MB RTX 5060 Ti, Windows); float32 stays NCHW
            self.net.to(memory_format=torch.channels_last)


def _d1_only(net: torch.nn.Module, *, per_pixel: bool = False) -> torch.fx.GraphModule:
    """Fuse resize + concatenation, drop the five auxiliary side maps (only `d1` is read), max pools on `fvm_conv`.

    Each RSU block's residual add runs in the epilogue of its last conv.
    """
    graph = tracer(REBNCONV).trace(net)
    for node in graph.nodes:
        if node.op == "output":
            node.args = (((node.args[0][0][0],),),)  # ([d1..d6], [features]) -> ([d1],)
    fuse_resize_cat(graph, per_pixel=per_pixel)
    fold_residual_adds(net, graph, REBNCONV)
    traced = torch.fx.GraphModule(net, graph)
    replace_maxpool(traced)
    graph.eliminate_dead_code()
    graph.lint()
    traced.recompile()
    return traced


def _rebnconv(m: REBNCONV, x: torch.Tensor, r: torch.Tensor | None = None) -> torch.Tensor:
    """`relu(bn(conv(x))) [+ r]` as one conv (the BatchNorm folded in) with an fp32 bias + ReLU (+ r) epilogue."""
    return conv_ep(m.conv_s1, x, act=ACT["relu"]) if r is None else conv_relu_add(m.conv_s1, x, r)


class Kernels(_Matting):
    """fp16 channels-last network, cuDNN fp16-accumulate convs with BatchNorm + ReLU epilogues."""

    module = Runner.module  # fp16-accumulate convolutions are cuDNN plans, not exportable operators

    def __init__(self, ctx: Context) -> None:
        """Build the network, fold each BatchNorm into its conv and the ReLU into the conv's epilogue."""
        super().__init__(ctx)
        per_pixel = "resize_cat_px" in ctx.card.kernel_libs_on(ctx.device)  # same bits
        net = _d1_only(_cpu_net(ctx, fold=True), per_pixel=per_pixel).to(ctx.device)
        for m in net.modules():
            if isinstance(m, REBNCONV):
                override(m, _rebnconv)
        prepare_generic(net, ctx.device, dilated="seg_conv" in ctx.card.kernel_libs_on(ctx.device))
        # 64-channel convs on CUTLASS too: no separate epilogue / residual pass (1080p 9.90 -> 8.92 ms, RTX 5060 Ti)
        fuse_narrow(net)
        self.dtype = torch.float16
        self.net = net
        self.resize = self.norm = None
        if "torch_resize" in ctx.card.kernel_libs_on(ctx.device) and (norm := mean_std(ctx.io)) is not None:
            from fastforks.kernels import torch_resize  # noqa: PLC0415 - optional kernel library

            self.resize, self.norm = torch_resize, norm

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.contiguous(memory_format=CL))[0][0]

    def __call__(self, image: torch.Tensor, trimap: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """`_Matting.__call__`; with `torch_resize` the resizes, normalisations and layout changes as 3 kernels."""
        tr, s, norm = self.resize, self.ctx.params.size, self.norm  # set together
        rgb = image.dtype == torch.float32 and image.shape[1] == 3  # noqa: PLR2004 - RGB
        if tr is None or norm is None or not (rgb and tr.supported(image)):
            return super().__call__(image, trimap)
        y = self._net(tr.bilinear_cl(image, (s, s), *norm))
        return {"alpha": tr.bilinear_minmax(y, image.shape[-2:], _TINY)[:, 0]}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph ports the hand-written network replaced
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(Portable),
    "kernels_mlx": mlx_wrap.port(Portable, kernels_fp16_only=True),
}
