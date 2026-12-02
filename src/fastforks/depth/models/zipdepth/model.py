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
from fastforks.shared.cuda_graphs import GraphCache

from .net import ZipDepth, fuse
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


class _FusedConv(torch.nn.Module):
    """`ReLU(conv(x) + bias)` of a fused RepVGG / conv + batch-norm pair as one `fvm_conv` kernel (fp16, NHWC)."""

    def __init__(self, conv: torch.nn.Conv2d) -> None:
        super().__init__()
        self.weight = conv.weight.detach().half().contiguous(memory_format=torch.channels_last)
        self.bias = conv.bias.detach().half()  # ty: ignore[unresolved-attribute]
        self.padding: tuple[int, int] = conv.padding  # ty: ignore[invalid-assignment] - numbers after `fuse`
        self.stride: tuple[int, int] = conv.stride  # ty: ignore[invalid-assignment]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from fastforks._optimize.conv_ops import conv_fused  # noqa: PLC0415 - loads fvm_conv (kernels mode only)

        return conv_fused(x, self.weight, self.bias, None, self.padding, self.stride, _RELU)


class Kernels(Portable):
    """fp16: the conv + ReLU pairs as fused `fvm_conv` kernels, the whole call replayed from a CUDA graph.

    Every dense convolution followed by a ReLU (the folded RepVGG blocks and conv + batch-norm pairs, except the
    3-channel stem, which the kernel does not take) runs as one fused conv + bias + ReLU kernel; the rest is the
    portable network. The resize, normalisation, network and the resize back run from one CUDA graph per input shape
    (captured on its second call): eagerly the call is bound by its ~200 kernel launches.
    """

    def __init__(self, ctx: Context) -> None:
        """The fp16 network with the fused convolutions; the graph cache."""
        super().__init__(ctx)
        for m in self.net.modules():
            c = getattr(m, "conv", None)
            act = getattr(m, "act", None)
            # the fused kernel reads 8-channel vectors: not the 3-channel stem
            if (
                isinstance(c, torch.nn.Conv2d)
                and isinstance(act, torch.nn.ReLU)
                and c.groups == 1
                and c.in_channels % 8 == 0
            ):
                m.conv, m.act = _FusedConv(c), torch.nn.Identity()
        self.graphs = GraphCache(self._run, graphs=2, capture_warmup=sys.platform != "linux")

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Relative inverse depth of a batch."""
        out = self.graphs.run((image.device, tuple(image.shape)), image) if image.is_cuda else None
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
