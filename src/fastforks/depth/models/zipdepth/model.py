"""ZipDepth runner: weights -> fused network and the forward pass (float32, or fp16 on CUDA).

Follows upstream `DepthInference`: the image is resized (bilinear, no antialiasing) so that its shorter side is
`short_side` (384) and both sides are multiples of 32 (rounded to nearest), normalised with the ImageNet mean / std,
run, and the inverse depth is resized back to the input size (bilinear, `align_corners=True`). Upstream resizes the
uint8 image with OpenCV's `INTER_LINEAR` and rounds to uint8 (11-bit fixed point); PyTorch's bilinear on the float
image differs from that by up to ~2e-3 end to end (1.4 % of the range), while the network on an identical input
matches to 4e-7 (rounding the resized image here did not close it). The network is the fused one (RepVGG blocks and
conv + batch norm folded into single convolutions).

`kernels`: eagerly the fp16 call is bound by its ~200 kernel launches (about 1.2 ms of GPU work, 5-7 ms per call on
Windows); the whole call replays from a CUDA graph, with the conv + ReLU pairs as fused `fvm_conv` kernels (another
12 % inside the graph). cuDNN fp16-accumulate plans (`cudnn_hacc`) were 10 % slower than cuDNN's own fp16 convolutions.
"""

from __future__ import annotations

import dataclasses
import sys
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.half import pure_half
from fastforks.depth._runner import Forward, Runner, scale
from fastforks.shared.bn_fold import bn_scale_shift
from fastforks.shared.cuda_graphs import GraphCache

from .net import MinimalCrossScale, MinimalMultiScale, UltraLightFusion, ZipDepth, _Fused, fuse
from .params import Params, network_size

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks.depth._runner import Context

_MLX_CACHE_MB = 512  # fixed: MLX buffer cache while this runner is the active one


def _net(ctx: Context) -> ZipDepth:
    p = ctx.params
    net = ZipDepth(list(p.dims), list(p.depths), p.dec_ch, p.half_dec_ch, unfold=p.unfold)
    load_strict(net, ctx.state_dict(), f"{ctx.variant.ref} checkpoint")
    return fuse(net.eval())  # ty: ignore[invalid-return-type]


def densify_grouped(net: torch.nn.Module) -> None:
    """Replace grouped 1x1 convolutions by dense ones with a block-diagonal weight (the same function).

    cuDNN runs a grouped 1x1 convolution on channels-last fp16 through layout transforms (the decoder's
    `proj_low` alone costs 1.6 of 5.5 ms at 480x640); the dense form is a plain GEMM and also takes `cudnn_hacc`.
    """
    for m in list(net.modules()):
        for name, c in list(m.named_children()):
            if isinstance(c, torch.nn.Conv2d) and c.groups > 1 and c.kernel_size == (1, 1):
                g, o, i = c.groups, c.out_channels, c.in_channels // c.groups
                w = c.weight.new_zeros(o, i * g, 1, 1)
                for k in range(g):
                    w[k * (o // g) : (k + 1) * (o // g), k * i : (k + 1) * i] = c.weight[
                        k * (o // g) : (k + 1) * (o // g)
                    ]
                d = torch.nn.Conv2d(i * g, o, 1, bias=c.bias is not None).to(w.device)
                d.weight.data.copy_(w)
                if c.bias is not None:
                    d.bias.data.copy_(c.bias.data)  # ty: ignore[unresolved-attribute]
                setattr(m, name, d)


def _prepare(ctx: Context, image: torch.Tensor) -> torch.Tensor:
    """`[B, 3, H, W]` in `[0, 1]` -> resized, normalised network input (float32)."""
    size = network_size(*image.shape[-2:], ctx.params.short_side)
    return scale(F.interpolate(image, size, mode="bilinear", align_corners=False), ctx.io)


def _restore(d: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Network output `[B, 1, h, w]` -> float32 `[B, H, W]` at the input size."""
    return F.interpolate(d.float(), tuple(size), mode="bilinear", align_corners=True)[:, 0]


class Portable(Runner):
    """Plain PyTorch: float32, or on CUDA the fused network in fp16 (channels-last, no autocast)."""

    dtypes = ("float32", "float16")
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _net(ctx).to(ctx.device)
        if ctx.dtype == "float16":
            densify_grouped(self.net)
            pure_half(self.net)

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        return _restore(self.net(_prepare(self.ctx, image)), image.shape[-2:])

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Relative inverse depth of a batch."""
        return {"inverse_depth": self._run(image)}

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[B, 3, H, W]` in `[0, 1]` -> inverse depth `[B, H, W]`."""
        return Forward(self.net, lambda _net, image: self._run(image))


class _GraphMlx(Portable):
    """FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the network by the exported-graph translation."""

    def __init__(self, ctx: Context) -> None:
        """Build the PyTorch network in float32 on the CPU, then export it to MLX."""
        from fastforks.shared.mlx_graph import MlxModule  # noqa: PLC0415 - MLX only (imports mlx)

        super().__init__(dataclasses.replace(ctx, dtype="float32"))
        self.ctx = ctx
        self._mlx = MlxModule(self.net, ctx.dtype)

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        return _restore(self._mlx(_prepare(self.ctx, image)), image.shape[-2:])


_RELU = 1  # fixed: the fused conv epilogue's ReLU code (`fastforks._optimize.conv_ops`)


def _dense(c: torch.nn.Conv2d) -> torch.Tensor:
    """The fp32 weight of a (grouped) 1x1 convolution as a dense `[O, I, 1, 1]` block-diagonal weight."""
    g, o, i = c.groups, c.out_channels, c.in_channels // c.groups
    w = c.weight.detach().float()
    d = w.new_zeros(o, i * g, 1, 1)
    for k in range(g):
        d[k * (o // g) : (k + 1) * (o // g), k * i : (k + 1) * i] = w[k * (o // g) : (k + 1) * (o // g)]
    return d


def _bn_affine(bn: torch.nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 `(scale, shift)` of an eval-mode batch norm."""
    return bn_scale_shift(bn.weight.detach(), bn.bias.detach(), bn.running_mean, bn.running_var, bn.eps, div=True)  # ty: ignore[invalid-argument-type]


class _FusedConv(torch.nn.Module):
    """`act(conv(x) + bias (+ res))` as one `fvm_conv` kernel (fp16, NHWC; buffers, so `pure_half` converts them)."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        act: int,
        padding: Sequence[int] = (0, 0),
        stride: Sequence[int] = (1, 1),
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight.detach().clone())
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        self.act, self.padding, self.stride = act, tuple(padding), tuple(stride)

    def forward(self, x: torch.Tensor, res: torch.Tensor | None = None) -> torch.Tensor:
        from fastforks._optimize.conv_ops import conv_fused  # noqa: PLC0415 - loads fvm_conv (kernels mode only)

        return conv_fused(x, self.weight, self.bias, res, self.padding, self.stride, self.act)  # ty: ignore[invalid-argument-type]

    @classmethod
    def of(cls, conv: torch.nn.Conv2d, act: int) -> _FusedConv:
        """A fused (dense, biased) convolution."""
        return cls(conv.weight, conv.bias, act, conv.padding, conv.stride)  # ty: ignore[invalid-argument-type]


class _Fusion(torch.nn.Module):
    """`UltraLightFusion` as 3 kernels instead of 6: the batch norm folded into both projections.

    The coarse projection runs before the upsampling (both are linear); the sum and ReLU are the fine projection's
    epilogue.
    """

    def __init__(self, m: UltraLightFusion) -> None:
        super().__init__()
        s, t = _bn_affine(m.bn)
        self.low = _FusedConv(_dense(m.proj_low) * s.view(-1, 1, 1, 1), None, 0)
        self.high = _FusedConv(_dense(m.proj_high) * s.view(-1, 1, 1, 1), t, _RELU)

    def forward(self, x_high: torch.Tensor, x_low: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(self.low(x_low), size=x_high.shape[2:], mode="bilinear", align_corners=False)
        return self.high(x_high, up)


class _MultiScale(torch.nn.Module):
    """`MinimalMultiScale` as one depthwise 5x5 conv: the dilated 3x3, the 3x3, the batch norm and the identity."""

    def __init__(self, m: MinimalMultiScale) -> None:
        super().__init__()
        s, t = _bn_affine(m.bn)
        w = torch.zeros(5, 5, s.numel(), device=s.device)
        w[1:4, 1:4] += m.branch1.weight.detach().float()[:, 0].permute(1, 2, 0) * s
        w[0::2, 0::2] += m.branch2.weight.detach().float()[:, 0].permute(1, 2, 0) * s
        w[2, 2] += 1.0
        self.register_buffer("weight", w)
        self.register_buffer("bias", t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from fastforks._optimize.conv_ops import dwconv  # noqa: PLC0415 - loads fvm_conv (kernels mode only)

        return dwconv(x, self.weight, self.bias, (1, 1), (2, 2), 0)  # ty: ignore[invalid-argument-type]


class _MaxPool5(torch.nn.Module):
    """SPPF's 5x5 / stride 1 max pool as the `fvm_conv` kernel."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from fastforks._optimize.conv_ops import maxpool  # noqa: PLC0415 - loads fvm_conv (kernels mode only)

        return maxpool(x, (5, 5), (1, 1), (2, 2))


class _CrossScale(torch.nn.Module):
    """`MinimalCrossScale` with the 0.3 folded into the projections and the sums as residual epilogues.

    Nearest upsampling and the 2x2 average pool (the adaptive pool at exactly half size) commute with the 1x1
    projections.
    """

    def __init__(self, m: MinimalCrossScale) -> None:
        super().__init__()
        self.up = _FusedConv(_dense(m.low_to_high) * 0.3, None, 0)
        self.down = _FusedConv(_dense(m.high_to_low) * 0.3, None, 0)

    def forward(self, x_high: torch.Tensor, x_low: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        from fastforks._optimize.conv_ops import avgpool  # noqa: PLC0415 - loads fvm_conv (kernels mode only)

        up = self.up(F.interpolate(x_low, size=x_high.shape[2:], mode="nearest"), x_high)
        return up, self.down(avgpool(x_high, (2, 2), (2, 2), (0, 0)), x_low)


def _kernelize(net: ZipDepth) -> None:
    """Swap the fused fp32 network's blocks for their `fvm_conv` forms (before `pure_half`, which converts them)."""
    enc, dec = net.encoder, net.decoder
    stem = enc.stem_half.conv  # 3 input channels, padded to the 8 of `input_nhwc8`
    w = F.pad(stem.weight.detach().float(), (0, 0, 0, 0, 0, 8 - stem.in_channels))
    enc.stem_half = _FusedConv(w, stem.bias, _RELU, stem.padding, stem.stride)  # ty: ignore[invalid-argument-type, invalid-assignment]
    for m in list(net.modules()):
        c, act = getattr(m, "conv", None), getattr(m, "act", None)
        if isinstance(m, _Fused) and isinstance(c, torch.nn.Conv2d) and isinstance(act, torch.nn.ReLU):
            m.conv, m.act = _FusedConv.of(c, _RELU), torch.nn.Identity()  # ty: ignore[invalid-assignment]
    for i, b in enumerate(enc.stage2):
        if isinstance(b, MinimalMultiScale):
            enc.stage2[i] = _MultiScale(b)
    enc.spp.m = _MaxPool5()  # ty: ignore[invalid-assignment]
    enc.cross_scale = _CrossScale(enc.cross_scale)  # ty: ignore[invalid-assignment]
    for name in ("fuse3", "fuse2", "fuse1", "fuse_half"):
        setattr(dec, name, _Fusion(getattr(dec, name)))


class Kernels(Portable):
    """fp16: the network's convolutions and fusions as `fvm_conv` kernels, the call replayable from a CUDA graph.

    Every dense convolution followed by a ReLU (the folded RepVGG blocks and conv + batch-norm pairs; the 3-channel
    stem on the 8-channel padded input) runs as one fused conv + bias + ReLU kernel; each decoder fusion is two fused
    1x1 convs (batch norm folded, the sum + ReLU in the epilogue) around the upsampling, the multi-scale block one
    depthwise 5x5 conv, the cross-scale exchange two residual 1x1 convs, SPPF's pools the `fvm_conv` max pool (about
    half the eager kernel launches of the portable fp16 call). With `cuda_graphs` the resize, normalisation, network
    and the resize back run from one CUDA graph per input shape (captured on its second call; on Linux only where
    measured, `fastforks._core.linux_graph_defaults`).
    """

    def __init__(self, ctx: Context) -> None:
        """The fp16 network with the `fvm_conv` blocks; the graph cache."""
        Runner.__init__(self, ctx)
        self.net = _net(ctx).to(ctx.device)
        _kernelize(self.net)
        densify_grouped(self.net)
        pure_half(self.net)
        self.graphs = GraphCache(self._run, graphs=2, capture_warmup=sys.platform != "linux")

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        from fastforks._optimize.conv_ops import input_nhwc8  # noqa: PLC0415 - loads fvm_conv (kernels mode only)

        return _restore(self.net(input_nhwc8(_prepare(self.ctx, image))), image.shape[-2:])

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Relative inverse depth of a batch."""
        use = image.is_cuda and self.ctx.params.cuda_graphs
        out = self.graphs.run((image.device, tuple(image.shape)), image) if use else None
        return {"inverse_depth": self._run(image) if out is None else out}

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool."""
        self.graphs.release()

    def module(self) -> torch.nn.Module:
        """No exportable module: the kernels are not PyTorch operations.

        Raises:
            NotImplementedError: Always (export `mode="portable"`).
        """
        msg = f"{type(self).__name__} has no exportable module"
        raise NotImplementedError(msg)


RUNNERS = {"portable": Portable, "kernels": Kernels}
GRAPH_RUNNERS = {"portable_mlx": _GraphMlx}
