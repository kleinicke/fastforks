"""MonSter++ runners: weights -> network and the portable / kernels forward passes."""

from __future__ import annotations

import dataclasses
import importlib
import threading
import types
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from fastforks._core.checkpoint import load_strict
from fastforks._core.preprocess import IMAGENET_MEAN, IMAGENET_STD
from fastforks.shared import mlx_wrap
from fastforks.stereo._runner import Forward, Runner

from .net.inference import fold_for_inference, forward_fast
from .net.monster import Monster

if TYPE_CHECKING:
    from fastforks.stereo._runner import Context


@dataclass(frozen=True)
class Params:
    """Architecture (card `[params]`) and load options (card `[options]`)."""

    encoder: str  # DINOv2 encoder of the Depth Anything V2 branch
    max_disp: int
    iters: int


def _import_off_stack(name: str) -> None:
    """Import `name` on a helper thread, off this stack.

    torch.fx.wrap keeps the frames of `torch._dynamo.utils`' first import (and their callers), which a meta-device
    factory call triggers lazily; run on this stack, they would hold the model (a local of the loader or the caller)
    until gc runs.
    """
    t = threading.Thread(target=importlib.import_module, args=(name,))
    t.start()
    t.join()


def _args(ctx: Context) -> types.SimpleNamespace:
    return types.SimpleNamespace(  # upstream evaluate_stereo.py defaults
        encoder=ctx.params.encoder,
        hidden_dims=[128] * 3,
        corr_levels=2,
        corr_radius=4,
        n_downsample=2,
        n_gru_layers=3,
        max_disp=ctx.params.max_disp,
        mixed_precision=False,  # the CUDA paths run in pure fp16 / fp32 weights instead of autocast
    )


def _skeleton(ctx: Context) -> Monster:
    return Monster(_args(ctx)).eval()


def _net(ctx: Context) -> Monster:
    assign = (
        ctx.device.type == "cuda"
        and ctx.variant.ref == "monster-plusplus-mix-all@1"
        and ctx.user_weights is None
        and ctx.user_state is None
    )
    if assign:
        _import_off_stack("torch._dynamo.utils")
    with torch.device("meta") if assign else nullcontext():
        net = Monster(_args(ctx))
    state = ctx.state_dict(key="state_dict")
    if assign:
        # The vendored constructor keeps these tensors outside the checkpoint.
        net.mean = torch.tensor(IMAGENET_MEAN, device="cpu")
        net.std = torch.tensor(IMAGENET_STD, device="cpu")
        load_strict(net, state, f"{ctx.variant.ref} checkpoint", assign=True)
        if ctx.dtype == "float16":
            # FastViT prepares its interpolation cache from the unrounded checkpoint table.
            encoder = net.mono_encoder
            position = encoder.pos_embed
            encoder.register_parameter("pos_embed", None)
            encoder.to(device=ctx.device, dtype=torch.float16)
            encoder.register_parameter(
                "pos_embed", torch.nn.Parameter(position.to(ctx.device), requires_grad=position.requires_grad)
            )
    else:
        net.load_state_dict(state)
    del state
    return net.eval().to(ctx.device)


class Portable(Runner):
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
        return {"disparity": self._run(self.net, left, right)}

    def module(self) -> torch.nn.Module:
        """The network; returns the disparity."""
        return Forward(self.net, self._run)


class Kernels(Runner):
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
        return {"disparity": self._forward(self.net, left, right, iters=self.ctx.params.iters)[:, 0]}


class MetalKernels(Portable):
    """Apple MPS: the portable network with Metal kernels for the geometry / correlation lookup and the ConvGRUs."""

    module = Runner.module  # the Metal kernels are not exportable

    def __init__(self, ctx: Context) -> None:
        """Build the network and switch it to the Metal kernels."""
        super().__init__(ctx)
        from fastforks._core import mps  # noqa: PLC0415 - MPS only

        mps.adapt(self.net)  # the faster / fp16-capable transposed convolutions, as for the portable runner
        from fastforks.kernels import stereo_metal  # noqa: PLC0415 - needs the kernel library
        from fastforks.kernels.stereo_metal.modules import patch_igev  # noqa: PLC0415

        from .net.geometry import FastGeoEncodingVolume  # noqa: PLC0415
        from .net.update import ConvGRU  # noqa: PLC0415

        patch_igev(self.net, FastGeoEncodingVolume, ConvGRU, stereo_metal.load(ctx.device))


class _MlxPortable(Runner):
    """The network in MLX operations (`shared.mlx_monster`: no exported graph), one pair per call."""

    batch = 1
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the MLX network from the conversion caches (the checkpoint only on a miss); no PyTorch one kept."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_monster, mlx_port  # noqa: PLC0415 - imports mlx

        run = dataclasses.replace(ctx, dtype=mlx_wrap.run_dtype(ctx))  # `mlx_wrap.port` builds this in float32
        dino = converted(
            run,
            mlx_monster.DINO_LAYOUT,
            lambda: mlx_monster.prepare_dino(ctx.state_dict(key="state_dict")),
            dtype=run.dtype,
            fp32=mlx_monster.fp32,
        )
        self.net = mlx_port.recorded(
            run,
            mlx_monster.LAYOUT,
            lambda net: mlx_monster.MlxMonster(net, run.dtype, ctx.params.iters, dino),
            real=lambda: _net(ctx),
            skeleton=lambda: _skeleton(ctx),
            sources=mlx_monster.SOURCES,
        )

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded pair."""
        from fastforks._core.mlx import to_mx, to_torch  # noqa: PLC0415 - imports mlx

        return {"disparity": to_torch(self.net(to_mx(left.float()), to_mx(right.float())))}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "kernels_mps": MetalKernels,
    "portable_mlx": mlx_wrap.port(_MlxPortable, attrs=(), cache_mb=512),
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, whole="disparity")}
