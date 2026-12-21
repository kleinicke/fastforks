"""U²-Net runners: weights -> network and the portable / kernels forward passes.

Inference as upstream's `u2net_test.py` (and rembg): the image resized to `size x size` (upstream: scikit-image
`resize`, bilinear with Gaussian anti-aliasing; here bilinear, antialiased), divided by its maximum (`ToTensorLab`),
ImageNet normalisation, the fused sigmoid map `d0`, min-max normalised (`normPRED`) and resized back to the image size
(bilinear; upstream: PIL on the 8-bit map).

`portable`: upstream's modules in plain PyTorch, fp32 or fp16; in fp16 each BatchNorm is folded into its conv (some
unnormalised conv outputs exceed the float16 range, e.g. 87 548 in `stage2d`). `kernels`: fp16 channels-last; each
conv -> BatchNorm -> ReLU block (`REBNCONV`) is one cuDNN fp16-accumulate conv (`cudnn_hacc`), the BatchNorm folded
into it, with the bias and the ReLU in an fp32 epilogue (`shared.cnn_kernels`); where the card lists `torch_resize`,
the pre- and post-processing resizes run there (same bits: the antialiased resize with the maximum, the normalised
fp16 channels-last input in one more pass; the min-max with the resize back).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._core.preprocess import mean_std
from fastforks._optimize.cnn import replace_maxpool
from fastforks.kernels import cudnn_hacc
from fastforks.matting._decoder import fold_residual_adds, fuse_resize_cat, tracer
from fastforks.matting._runner import Forward, Runner, scale
from fastforks.shared import mlx_wrap
from fastforks.shared.cnn_kernels import ACT, CL, conv_ep, conv_relu_add, fold_bn, fuse_narrow, prepare_generic
from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunableImageGraph

from .net import U2NET, U2NETP
from .net.u2net import REBNCONV
from .params import Params

if TYPE_CHECKING:
    from fastforks.matting._runner import Context


def _skeleton(p: Params) -> torch.nn.Module:
    """The network of `p` without weights."""
    return {"u2net": U2NET, "u2netp": U2NETP}[p.arch](3, 1)


def _cpu_net(ctx: Context, *, fold: bool) -> torch.nn.Module:
    net = _skeleton(ctx.params)
    net.load_state_dict(ctx.state_dict())
    if fold:
        for m in net.modules():
            if isinstance(m, REBNCONV):
                fold_bn(m.conv_s1, m.bn_s1)
    return net.eval()


_TINY = 1e-8  # fixed: our floor of the normalisation divisors (constant image / map: not 0 / 0)


class _Matting(TunableImageGraph, Runner):
    """Resize, divide by the maximum, normalise, network (`d0`), min-max, resize back."""

    Params = Params
    batch = None
    # network pixels (images x size^2) per call: the eager call is launch bound (RTX 5060 Ti, Windows, fp16, 8 images:
    # u2netp 14.1 -> 3.7 ms per image, u2net 14.1 -> 6.2; kernels 2.9 -> 2.5, 4.9 -> 3.9)
    net_pixels = 1_300_000
    net: torch.nn.Module
    dtype: torch.dtype

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)[0]

    def _nets(self, x: torch.Tensor) -> torch.Tensor:
        step = max(1, self.net_pixels // (x.shape[-2] * x.shape[-1]))
        return torch.cat([self._net(x[i : i + step]) for i in range(0, len(x), step)])

    def __call__(self, image: torch.Tensor, trimap: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Alpha `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        s = self.ctx.params.size
        x = F.interpolate(image, (s, s), mode="bilinear", align_corners=False, antialias=True)
        x = x / x.amax((1, 2, 3), keepdim=True).clamp_min(_TINY)  # a black image stays black, not 0 / 0
        y = self._nets(scale(x, self.ctx.io).to(self.dtype)).float()
        lo, hi = y.amin((1, 2, 3), keepdim=True), y.amax((1, 2, 3), keepdim=True)
        y = (y - lo) / (hi - lo).clamp_min(_TINY)  # a constant map stays 0, not 0 / 0
        return {"alpha": F.interpolate(y, image.shape[-2:], mode="bilinear", align_corners=False)[:, 0]}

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
        self.net = _cpu_net(ctx, fold=self.dtype == torch.float16)
        if ctx.device.type == "cuda" and self.dtype == torch.float16:
            # The affine and running statistics are already folded into conv_s1.
            for block in self.net.modules():
                if isinstance(block, REBNCONV):
                    block.set_submodule("bn_s1", torch.nn.Identity())
            self.net.to(memory_format=CL)
        self.net.to(ctx.device, self.dtype)


def _rebnconv(m: REBNCONV, x: torch.Tensor, r: torch.Tensor | None = None) -> torch.Tensor:
    """`relu(bn(conv(x))) [+ r]` as one conv (the BatchNorm folded in) with an fp32 bias + ReLU (+ r) epilogue."""
    return conv_ep(m.conv_s1, x, act=ACT["relu"]) if r is None else conv_relu_add(m.conv_s1, x, r)


def _alpha_only(net: torch.nn.Module, *, per_pixel: bool = False) -> torch.fx.GraphModule:
    """Fuse resize followed by concatenation, discard the six auxiliary side-map sigmoids, max pools on `fvm_conv`.

    Each RSU block's residual add runs in the epilogue of its last conv.
    """
    graph = tracer(REBNCONV).trace(net)
    for node in graph.nodes:
        if node.op == "output":
            node.args = (node.args[0][0],)  # U2NET and U2NETP return seven maps
    fuse_resize_cat(graph, per_pixel=per_pixel)
    fold_residual_adds(net, graph, REBNCONV)
    traced = torch.fx.GraphModule(net, graph)
    replace_maxpool(traced)
    graph.eliminate_dead_code()
    graph.lint()
    traced.recompile()
    return traced


class Kernels(_Matting):
    """fp16 channels-last network, cuDNN fp16-accumulate convs with BatchNorm + ReLU epilogues."""

    module = Runner.module  # fp16-accumulate convolutions are cuDNN plans, not exportable operators

    def __init__(self, ctx: Context) -> None:
        """Build the network, fold each BatchNorm into its conv and the ReLU into the conv's epilogue."""
        super().__init__(ctx)
        per_pixel = "resize_cat_px" in ctx.card.kernel_libs_on(ctx.device)  # same bits
        net = _alpha_only(_cpu_net(ctx, fold=True), per_pixel=per_pixel).to(ctx.device)
        for m in net.modules():
            if isinstance(m, REBNCONV):
                override(m, _rebnconv)
        prepare_generic(net, ctx.device, dilated="seg_conv" in ctx.card.kernel_libs_on(ctx.device))
        for node in net.graph.nodes:  # RSU tails (64 channels) on CUTLASS: the residual add in its epilogue
            if node.op == "call_module" and len(node.args) == 2:  # noqa: PLR2004 - conv input, residual
                fuse_narrow(net.get_submodule(str(node.target)))
        self.dtype = torch.float16
        self.net = net
        self.resize = None  # `torch_resize` where the card lists it and the network input is mean / std normalised
        if "torch_resize" in ctx.card.kernel_libs_on(ctx.device) and (norm := mean_std(ctx.io)) is not None:
            from fastforks.kernels import torch_resize  # noqa: PLC0415 - optional kernel library

            self.resize, self.norm = torch_resize, norm
        self.graphs = SmallShapeGraphs(
            self.net,
            pixels=self.net_pixels,
            graphs=2,  # a batch's full chunks and its last one
            enabled=ctx.params.cuda_graphs,
            capture_after=cudnn_hacc.capture_after(),
            capture_warmup=cudnn_hacc.BUILD_AFTER > 0,
        )

    def release_graphs(self) -> None:
        """Release the fixed-resolution network graph and its workspace."""
        self.graphs.release()

    def _net(self, x: torch.Tensor) -> torch.Tensor:
        return self.graphs(x.contiguous(memory_format=CL))

    def __call__(self, image: torch.Tensor, trimap: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """`_Matting.__call__`, its resizes on `torch_resize` (same bits) where the card lists it."""
        tr, s = self.resize, self.ctx.params.size
        rgb = image.dtype == torch.float32 and image.shape[1] == 3  # noqa: PLR2004 - norm_cl: float32 RGB
        if tr is None or not (rgb and tr.antialias_supported(image, (s, s))):
            return super().__call__(image, trimap)
        part = torch.empty((len(image), tr.blocks((s, s))), device=image.device)
        y = self._nets(tr.norm_cl(tr.antialias(image, (s, s), part), part, _TINY, *self.norm))
        return {"alpha": tr.bilinear(y, image.shape[-2:], norm=tr.minmax(y, _TINY))[:, 0]}


class _OneImage(Portable):
    """Portable for the MLX port: one image per call, as before batching (not measured on Apple GPUs)."""

    batch = 1


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_OneImage)}
