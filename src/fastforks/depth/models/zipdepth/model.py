"""ZipDepth runner: weights -> fused network and the forward pass (float32, or fp16 on CUDA).

Follows upstream `DepthInference`: the image is resized (bilinear, no antialiasing) so that its shorter side is
`short_side` (384) and both sides are multiples of 32 (rounded to nearest), normalised with the ImageNet mean / std,
run, and the inverse depth is resized back to the input size (bilinear, `align_corners=True`). Upstream resizes the
uint8 image with OpenCV's `INTER_LINEAR` and rounds to uint8 (11-bit fixed point); PyTorch's bilinear on the float
image differs from that by up to ~2e-3 end to end (1.4 % of the range), while the network on an identical input
matches to 4e-7 (rounding the resized image here did not close it). The network is the fused one (RepVGG blocks and
conv + batch norm folded into single convolutions).

There is no kernels mode: the network is GPU-bound at ~3 ms (480x640 and 1080x1920 alike), CUDA graphs changed nothing
and cuDNN fp16-accumulate plans were 10 % slower than cuDNN's own fp16 convolutions (measured 2026-11-28).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.half import pure_half
from fastforks.depth._runner import Forward, Runner, scale

from .net import ZipDepth, fuse

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks._core.mlx import mx
    from fastforks.depth._runner import Context

MULTIPLE = 32  # fixed: the encoder's total stride
_MLX_CACHE_MB = 512  # fixed: MLX buffer cache while this runner is the active one


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    dims: tuple[int, ...]  # encoder channels per stage
    depths: tuple[int, ...]  # RepVGG blocks per stage
    dec_ch: int  # decoder width
    half_dec_ch: int  # width of the half-resolution decoder stage
    unfold: bool  # convex x2 upsampling by unfolding (False: the unfold-free blend of the NPU variant)
    short_side: int  # target length of the shorter side of the network input


def network_size(h: int, w: int, short_side: int) -> tuple[int, int]:
    """Upstream `_compute_target_size`: the shorter side scaled to `short_side`, both rounded to multiples of 32."""
    s = short_side / min(h, w)
    return max(MULTIPLE, round(h * s / MULTIPLE) * MULTIPLE), max(MULTIPLE, round(w * s / MULTIPLE) * MULTIPLE)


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


class Mlx(Runner):
    """Apple MLX: the fused network written in MLX operations (`mlx_net`); resizing and normalising stay on torch."""

    dtypes = ("float32", "float16")
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        p = ctx.params

        def skeleton() -> torch.nn.Module:
            return fuse(ZipDepth(list(p.dims), list(p.depths), p.dec_ch, p.half_dec_ch, unfold=p.unfold).eval())

        self.net = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.Network(net, ctx.dtype),
            real=lambda: _net(ctx),
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )
        request_cache(self, _MLX_CACHE_MB)

    def _depth(self, x: torch.Tensor) -> mx.array:
        from fastforks._core.mlx import to_mx  # noqa: PLC0415 - imports mlx

        return self.net(to_mx(x).transpose(0, 2, 3, 1))

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Relative inverse depth of a batch."""
        from fastforks._core.mlx import to_torch  # noqa: PLC0415 - imports mlx

        d = to_torch(self._depth(_prepare(self.ctx, image)))
        return {"inverse_depth": _restore(d[:, None], image.shape[-2:])}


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


RUNNERS = {"portable": Portable, "portable_mlx": Mlx}
GRAPH_RUNNERS = {"portable_mlx": _GraphMlx}
