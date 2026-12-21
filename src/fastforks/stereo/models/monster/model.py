"""MonSter runners: weights -> network and the portable / kernels forward passes."""

from __future__ import annotations

import types
from typing import TYPE_CHECKING, cast

from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import TunablePairStage
from fastforks.stereo._runner import Forward, IgevMetal, Runner

from .net.geometry import FastGeoEncodingVolume
from .net.inference import fold_for_inference, forward_fast
from .net.monster import Monster
from .net.update import ConvGRU
from .params import Params

if TYPE_CHECKING:
    import torch

    from fastforks.stereo._runner import Context


def _skeleton(ctx: Context) -> Monster:
    args = types.SimpleNamespace(  # upstream evaluate_stereo.py defaults
        encoder=ctx.params.encoder,
        hidden_dims=[128] * 3,
        corr_levels=2,
        corr_radius=4,
        n_downsample=2,
        n_gru_layers=3,
        max_disp=ctx.params.max_disp,
        mixed_precision=False,  # the CUDA paths run in pure fp16 / fp32 weights instead of autocast
    )
    return Monster(args).eval()


def _net(ctx: Context) -> Monster:
    with ctx.checkpoint_build() as apply_state:
        net = _skeleton(ctx)
        apply_state(net, ctx.state_dict())
    return net.to(ctx.device)


class _Mono(TunablePairStage["tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]"], Runner):
    """Only capture the encoder. Scale alignment selects valid pixels from each new prediction."""

    net: torch.nn.Module

    def _forward_pair(
        self, left: torch.Tensor, right: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        return cast("Monster", self.net).infer_mono(left, right)


class Portable(_Mono):
    """Plain PyTorch: BatchNorm as fp32 affine, pure fp16 (CUDA) or fp32 weights, NHWC on CUDA, SDPA ViT attention."""

    deterministic_cudnn = True

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _net(ctx)
        fold_for_inference(self.net, half=ctx.dtype == "float16", channels_last=ctx.device.type == "cuda")

    def _run(self, net: Monster, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return forward_fast(net, left, right, iters=self.ctx.params.iters)[:, 0]

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded batch."""
        return {
            "disparity": forward_fast(self.net, left, right, iters=self.ctx.params.iters, encode=self._run_pair)[:, 0]
        }

    def module(self) -> torch.nn.Module:
        """The network; returns the disparity."""
        return Forward(self.net, self._run)


class Kernels(_Mono):
    """Our kernels: fused GRUs / lookups, fp16-accumulate convolutions, fastbb ViT, fp16 NHWC."""

    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network and the kernel state."""
        super().__init__(ctx)
        from .kernels.inference import forward_kernels, prepare_kernels  # noqa: PLC0415 - needs the kernel libraries

        self.net = _net(ctx)
        prepare_kernels(self.net, ctx.device)
        self._forward = forward_kernels

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded pair."""
        return {
            "disparity": self._forward(self.net, left, right, iters=self.ctx.params.iters, encode=self._run_pair)[:, 0]
        }


class MetalKernels(IgevMetal, Portable):
    """Apple MPS: the portable network with Metal kernels for the geometry / correlation lookup and the ConvGRUs."""

    geo, gru = FastGeoEncodingVolume, ConvGRU


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "kernels_mps": MetalKernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, whole="disparity")}
