"""MoCha-Stereo runners: weights -> network and the portable / kernels forward passes."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from fastforks.kernels import cudnn_hacc
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.stereo._runner import Forward, Runner

from .net.inference import fold_for_inference, forward_fast
from .net.mocha_stereo import Mocha

if TYPE_CHECKING:
    from fastforks.stereo._runner import Context


@dataclass(frozen=True)
class Params:
    """Architecture (card `[params]`) and load options (card `[options]`)."""

    max_disp: int
    mccv: bool  # motif channel correlation volume (V1); V2 feeds the plain left features to the hourglass
    iters: int
    cuda_graphs: bool  # kernels replays CUDA graphs for small repeated shapes


class _LeftFeatures(torch.nn.Module):
    """MoCha-V2 stand-in for the MCCV: the hourglass reads the left features (see the card)."""

    def forward(self, features_left: list[torch.Tensor], _features_right: list[torch.Tensor]) -> list[torch.Tensor]:
        return list(features_left)


def _skeleton(ctx: Context) -> Mocha:
    """The network without weights (its structure only)."""
    args = types.SimpleNamespace(  # upstream evaluate_stereo.py defaults
        hidden_dims=[128] * 3,
        n_downsample=2,
        n_gru_layers=3,
        corr_levels=2,
        corr_radius=4,
        max_disp=ctx.params.max_disp,
        mixed_precision=False,  # the CUDA path runs in pure fp16 weights instead of autocast
    )
    net = Mocha(args)
    if not ctx.params.mccv:
        net.mccv = _LeftFeatures()  # ty: ignore[invalid-assignment] - same call signature
    return net


def _net(ctx: Context) -> Mocha:
    net = _skeleton(ctx)
    sd = ctx.state_dict()
    if not ctx.params.mccv:
        sd = {k: v for k, v in sd.items() if not k.startswith("CCV.")}
    net.load_state_dict(sd)
    return net.eval().to(ctx.device)


class Portable(Runner):
    """Plain PyTorch: fp32 BatchNorm affine, merged LSTM gate convs, pure fp16 (CUDA) or fp32 weights, NHWC on CUDA."""

    batch = None
    # pixels (pairs x H x W) per network call: the eager call is launch bound at small sizes (RTX 5060 Ti,
    # Windows, 8 pairs 480 x 640: 294.9 -> 214.4 ms per pair)
    batch_pixels = 1_300_000

    deterministic_cudnn = True

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _net(ctx)
        fold_for_inference(self.net, half=ctx.dtype == "float16", channels_last=ctx.device.type == "cuda")

    def _run(self, net: Mocha, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return forward_fast(net, left, right, iters=self.ctx.params.iters)[:, 0]

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded batch."""
        return {"disparity": self._run(self.net, left, right)}

    def module(self) -> torch.nn.Module:
        """The network; returns the disparity."""
        return Forward(self.net, self._run)


_GRAPH_PIXELS = 1_000_000  # fixed: batch x padded H x W; launch-bound up to KITTI 375x1242, measured
# Windows (RTX 5060 Ti, mocha-v1, eager -> graph): 544x960 201 -> 153 ms, 720p 298 -> 274 ms (1750 -> 1266 MiB reserved)
_GRAPHS = 2  # fixed: graph cache policy


class Kernels(Runner):
    """Our kernels: fp16-accumulate convs with fused epilogues (incl. the LSTM gates), geometry lookup, fp16 NHWC.

    A repeated input shape up to `_GRAPH_PIXELS` replays a CUDA graph (`fastforks.shared.cuda_graphs`): the eager
    pass is launch-bound there.
    """

    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network and the kernel state."""
        super().__init__(ctx)
        from .kernels.inference import forward_kernels, prepare_kernels  # noqa: PLC0415 - needs the kernel libraries

        self.net = _net(ctx)
        prepare_kernels(self.net, ctx.device)
        self._forward = forward_kernels
        self._graphs = SmallShapeGraphs(
            self._run,
            pixels=_GRAPH_PIXELS,
            graphs=_GRAPHS,
            enabled=ctx.params.cuda_graphs,
            capture_after=cudnn_hacc.capture_after(),
            # The same shape's eager calls prepare its cuDNN plans on Linux.
            capture_warmup=sys.platform != "linux" or cudnn_hacc.BUILD_AFTER > 0,
        )

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self._graphs.release()

    def _run(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return self._forward(self.net, left, right, iters=self.ctx.params.iters)[:, 0]

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded pair."""
        return {"disparity": self._graphs(left, right)}


class MetalKernels(Portable):
    """Apple MPS: the portable network with its geometry / correlation lookup as Metal kernels (not its LSTMs)."""

    batch = 1  # not measured on Apple GPUs

    module = Runner.module  # the Metal kernels are not exportable

    def __init__(self, ctx: Context) -> None:
        """Build the network and switch it to the Metal kernels."""
        super().__init__(ctx)
        from fastforks._core import mps  # noqa: PLC0415 - MPS only

        mps.adapt(self.net)  # the faster / fp16-capable transposed convolutions, as for the portable runner
        from fastforks.kernels import stereo_metal  # noqa: PLC0415 - needs the kernel library
        from fastforks.kernels.stereo_metal.modules import patch_igev  # noqa: PLC0415

        from .net.geometry import FastGeoEncodingVolume  # noqa: PLC0415

        patch_igev(self.net, FastGeoEncodingVolume, None, stereo_metal.load(ctx.device))


class _OnePair(Portable):
    """Portable for the MLX port: one pair per call, as before batching (not measured on Apple GPUs)."""

    batch = 1


class _MlxPortable(Runner):
    """The network in MLX operations (`mlx_net`), one pair per call, loaded from the conversion cache."""

    batch = 1
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the MLX network from the conversion cache (the checkpoint only on a miss)."""
        super().__init__(ctx)
        import dataclasses  # noqa: PLC0415

        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        run = dataclasses.replace(ctx, dtype=mlx_wrap.run_dtype(ctx))
        p = ctx.params
        self.net = mlx_port.recorded(
            run,
            mlx_net.LAYOUT,
            lambda net: mlx_net.MlxMocha(net, run.dtype, p.iters, p.mccv),
            real=lambda: _net(ctx),
            skeleton=lambda: _skeleton(ctx),
            sources=mlx_net.SOURCES,
        )

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded pair."""
        from fastforks._core.mlx import to_mx, to_torch  # noqa: PLC0415 - imports mlx

        return {"disparity": to_torch(self.net(to_mx(left.float()), to_mx(right.float())))}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "kernels_mps": MetalKernels,
    "portable_mlx": mlx_wrap.port(_MlxPortable, attrs=(), cache_mb=128),
}
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_OnePair, whole="disparity")}
