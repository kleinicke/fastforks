"""BridgeDepth runner: weights -> network and the portable forward pass."""

from __future__ import annotations

import dataclasses
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

from fastforks._core import mps
from fastforks._core.deferred_init import skipped_init
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.stereo._runner import Forward, Runner

from .net.bridgedepth import BridgeDepth
from .net.inference import forward, prepare

if TYPE_CHECKING:
    import torch

    from fastforks.stereo._runner import Context


@dataclass(frozen=True)
class Params:
    """Architecture (card `[params]`)."""

    encoder: str  # DINOv2 encoder of the Depth Anything V2 branch
    backbone: str  # stereo feature encoder: "resnet" (upstream BasicEncoder-style) or "convnext" (ConvNeXt-T + DPT)
    backbone_channels: int
    max_disp: int
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes


class _CfgNode(dict):
    """Stand-in for the checkpoint's yacs `CfgNode` (`model_config`, unused: the card holds the architecture)."""


def _cfg(p: Params) -> SimpleNamespace:
    """Upstream's config (bridgedepth/config/default.py + the checkpoint's model_config) for the card's params."""
    return SimpleNamespace(
        BACKBONE=SimpleNamespace(
            MODEL_TYPE=p.backbone, NORM_FN="instance", OUT_CHANNELS=p.backbone_channels, DROP_PATH=0.0
        ),
        DPN=SimpleNamespace(MAX_DISP=p.max_disp, COST_GROUP=4, NUM_PROPOSALS=2, CONTEXT_DIM=64),
        NMP=SimpleNamespace(
            PROP_EMBED_DIM=128,
            INFER_EMBED_DIM=128,
            MLP_RATIO=4,
            SPLIT_SIZE=1,
            WINDOW_SIZE=6,
            REFINE_WINDOW_SIZE=4,
            PROP_N_HEADS=4,
            INFER_N_HEADS=4,
            NUM_PROP_LAYERS=5,
            NUM_INFER_LAYERS=5,
            NUM_REFINE_LAYERS=5,
            RETURN_INTERMEDIATE=True,
            ATTN_DROP=0.0,
            PROJ_DROP=0.0,
            DROP_PATH=0.0,
            DROPOUT=0.0,
        ),
        BRIDGEDEPTH=SimpleNamespace(ENCODER_VIT=p.encoder),
    )


def _skeleton(ctx: Context) -> BridgeDepth:
    return BridgeDepth(_cfg(ctx.params)).eval()


def _state(ctx: Context) -> dict[str, torch.Tensor]:
    return ctx.state_dict(key="model", strip="", extra={("bridgedepth.config.config", "CfgNode"): _CfgNode})


_HOST_PREPARED_CHECKPOINTS = frozenset(("bridgedepth-rvc-pretrain@1", "bridgedepth-sf@1"))


def _prepare_on_host(ctx: Context) -> bool:
    return (
        sys.platform == "linux"
        and ctx.mode == "kernels"
        and ctx.device.type == "cuda"
        and ctx.dtype == "float16"
        and ctx.variant.ref in _HOST_PREPARED_CHECKPOINTS
        and ctx.user_weights is None
        and ctx.user_state is None
    )


def _checkpoint_model(ctx: Context, *, assign: bool = False) -> BridgeDepth:
    # The two verified official checkpoints supply every parameter and buffer at the native dtype and layout.
    with skipped_init() if assign else nullcontext():
        net = _skeleton(ctx)
    net.load_state_dict(_state(ctx), assign=assign)
    return net.eval()


def _net(ctx: Context) -> BridgeDepth:
    return _checkpoint_model(ctx).to(ctx.device)


class Portable(Runner):
    """Plain PyTorch: float16 autocast with float16 LayerNorms (CUDA) or float32, SDPA ViT attention."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = prepare(_net(ctx), half=ctx.dtype == "float16")

    def _run(self, net: BridgeDepth, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        with mps.quiet_nd_padding(left.device):  # the window attention pads 6-D tensors
            return forward(net, left, right, half=self.ctx.dtype == "float16")

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded batch."""
        return {"disparity": self._run(self.net, left, right)}

    def module(self) -> torch.nn.Module:
        """The network; returns the disparity."""
        return Forward(self.net, self._run)


_GRAPH_PIXELS = 600_000  # fixed: batch x padded H x W; launch-bound up to KITTI 375x1242, measured
# Windows (RTX 5060 Ti, eager -> graph): 544x960 110.7 -> 102.9 ms; 720x1280 gains 3 %
_GRAPHS = 2  # fixed: graph cache policy


class Kernels(Runner):
    """Our kernels: the portable float16 path with the window attention as one fused kernel and the fp16 DINOv2.

    A repeated input shape up to `_GRAPH_PIXELS` replays a CUDA graph (`fastforks.shared.cuda_graphs`): the eager
    pass is launch-bound there.
    """

    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network and load the kernels."""
        super().__init__(ctx)
        from .kernels.inference import forward_kernels, prepare_kernels  # noqa: PLC0415 - needs the kernel libraries

        stage_on_cpu = _prepare_on_host(ctx)
        net = _checkpoint_model(ctx, assign=True) if stage_on_cpu else _net(ctx)
        self.net = prepare_kernels(net, ctx.device, stage_on_cpu=stage_on_cpu)
        self._forward = forward_kernels
        self._graphs = SmallShapeGraphs(self._run, pixels=_GRAPH_PIXELS, graphs=_GRAPHS, enabled=ctx.params.cuda_graphs)

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self._graphs.release()

    def _run(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return self._forward(self.net, left, right)

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded batch."""
        return {"disparity": self._graphs(left, right)}


class MetalKernels(Portable):
    """Apple MPS: the portable float16 path with every window attention as one Metal kernel (`win_rpe_attn`)."""

    module = Runner.module  # the Metal kernel is not exportable

    def __init__(self, ctx: Context) -> None:
        """Build the network and swap in the kernel."""
        super().__init__(ctx)
        from fastforks._core import mps  # noqa: PLC0415 - MPS only

        mps.adapt(self.net)  # the faster / fp16-capable transposed convolutions, as for the portable runner
        from fastforks.kernels import stereo_metal  # noqa: PLC0415 - needs the Metal library

        from .kernels.inference import use_metal_attention  # noqa: PLC0415

        use_metal_attention(self.net, stereo_metal.load(ctx.device))


class _MlxPortable(Runner):
    """The network in MLX operations (`mlx_net`: no exported graph), one pair per call."""

    batch = 1
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the MLX network from the conversion caches (the checkpoint only on a miss); no PyTorch one kept."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        run = dataclasses.replace(ctx, dtype=mlx_wrap.run_dtype(ctx))  # `mlx_wrap.port` builds this in float32
        dino = converted(
            run,
            mlx_net.DINO_LAYOUT,
            lambda: mlx_net.prepare_dino(_state(ctx)),
            dtype=run.dtype,
            fp32=mlx_net.fp32,
        )
        self.net = mlx_port.recorded(
            run,
            mlx_net.LAYOUT,
            lambda net: mlx_net.MlxBridgeDepth(net, run.dtype, ctx.params.max_disp, dino),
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
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, whole="disparity")}
