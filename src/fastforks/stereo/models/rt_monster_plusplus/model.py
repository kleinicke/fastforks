"""RT-MonSter++ runner: weights -> network and the portable forward pass."""

from __future__ import annotations

import dataclasses
import types
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastforks.kernels import cudnn_hacc
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache
from fastforks.stereo._runner import Forward, Runner

from .net.inference import forward_fast, prepare
from .net.monster import Monster

if TYPE_CHECKING:
    import torch

    from fastforks.stereo._runner import Context


@dataclass(frozen=True)
class Params:
    """Architecture (card `[params]`)."""

    encoder: str  # DINOv2 encoder of the Depth Anything V2 branch
    max_disp: int
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes


def _skeleton(ctx: Context) -> Monster:
    args = types.SimpleNamespace(  # upstream RT-MonSter++/evaluate_stereo.py defaults
        encoder=ctx.params.encoder,
        hidden_dims=[32, 64, 96],
        corr_radius=[2, 2, 4],
        n_downsample=2,
        n_gru_layers=3,
        max_disp=ctx.params.max_disp,
        mixed_precision=False,  # the CUDA path runs fp16 weights + autocast itself
    )
    return Monster(args).eval()


def _net(ctx: Context) -> Monster:
    net = _skeleton(ctx)
    net.load_state_dict(ctx.state_dict(key="state_dict"))  # {"state_dict": ...} checkpoint
    return net.to(ctx.device)


class Portable(Runner):
    """Plain PyTorch: fp16 weights + fp16 autocast (CUDA) or fp32, NHWC on CUDA, SDPA ViT attention."""

    batch = None
    # pixels (pairs x H x W) per network call: the eager call is launch bound at small sizes (RTX 5060 Ti,
    # Windows, 8 pairs 480 x 640: 45.1 -> 23.3 ms per pair)
    batch_pixels = 1_300_000

    deterministic_cudnn = True

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _net(ctx)
        prepare(self.net, half=ctx.dtype == "float16", channels_last=ctx.device.type == "cuda")

    @staticmethod
    def _run(net: Monster, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return forward_fast(net, left, right)[:, 0]

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded batch."""
        return {"disparity": self._run(self.net, left, right)}

    def module(self) -> torch.nn.Module:
        """The network; returns the disparity."""
        return Forward(self.net, self._run)


# Small inputs are launch-bound (the kernels path is ~1100 launches, ~32 ms of host time at 375x1242, more than its GPU
# time), so a repeated shape replays a CUDA graph (`fastforks.shared.cuda_graphs`). Above `_GRAPH_PIXELS` (batch x
# padded H x W) the GPU is the limit and the graph's activation pool would only cost memory; `_GRAPHS` bounds the
# cached shapes. Option `cuda_graphs = false` turns it off; `release_graphs()` frees the pool.
_GRAPH_PIXELS = 700_000  # fixed: launch-bound threshold, measured
_GRAPHS = 2  # fixed: graph cache policy


class Kernels(Runner):
    """Our kernels: the portable fp16 path with the fp16 DINOv2 and the convs on the fp16-accumulate kernels.

    The 4th call at a small shape (<= `_GRAPH_PIXELS`) captures a CUDA graph of the forward; later calls at it
    replay the graph (31 vs 41 ms at 375x1242, ~1.1 GB more reserved memory until `release_graphs()`).
    """

    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network and load the kernels."""
        super().__init__(ctx)
        from .kernels.inference import forward_kernels, prepare_kernels  # noqa: PLC0415 - needs the kernel libraries

        net = self.net = prepare_kernels(_net(ctx), ctx.device)
        self._forward = forward_kernels
        self._cache = (
            GraphCache(
                lambda left, right: forward_kernels(net, left, right),  # not `self`: no cycle, freed by `del`
                graphs=_GRAPHS,
                capture_after=cudnn_hacc.capture_after(),
            )
            if ctx.params.cuda_graphs and ctx.device.type == "cuda"
            else None
        )

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        if self._cache is not None:
            self._cache.release()

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded batch."""
        if self._cache is not None and left.shape[0] * left.shape[-2] * left.shape[-1] <= _GRAPH_PIXELS:
            key = (left.device, left.dtype, right.dtype, tuple(left.shape), tuple(right.shape))
            out = self._cache.run(key, left, right)
            if out is not None:
                return {"disparity": out}
        elif self._cache is not None and self._cache.graphs:  # a GPU-bound input: no small shape's pool next to it
            self._cache.release()
        return {"disparity": self._forward(self.net, left, right)}


class _OnePair(Portable):
    """Portable for the MLX port: one pair per call, as before batching (not measured on Apple GPUs)."""

    batch = 1


class _MlxPortable(Runner):
    """The network in MLX operations (`shared.mlx_rt_monster`: no exported graph), one pair per call."""

    batch = 1
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the MLX network from the conversion caches (the checkpoint only on a miss); no PyTorch one kept."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_monster, mlx_port, mlx_rt_monster  # noqa: PLC0415 - imports mlx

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
            mlx_rt_monster.LAYOUT,
            lambda net: mlx_rt_monster.MlxRtMonster(net, run.dtype, dino),
            real=lambda: _net(ctx),
            skeleton=lambda: _skeleton(ctx),
            sources=mlx_rt_monster.SOURCES,
        )

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded pair."""
        from fastforks._core.mlx import to_mx, to_torch  # noqa: PLC0415 - imports mlx

        return {"disparity": to_torch(self.net(to_mx(left.float()), to_mx(right.float())))}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": mlx_wrap.port(_MlxPortable, attrs=(), cache_mb=128),
    # the same network: no separate kernels on MLX (Winograd convs gain nothing on it: fp16 994 x 1482 takes 612 ms
    # with `mg._KERNELS` set and without; the graph port's kernels mode 585-611)
    "kernels_mlx": mlx_wrap.port(_MlxPortable, attrs=(), cache_mb=128),
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(_OnePair, whole="disparity"),
    "kernels_mlx": mlx_wrap.port(_OnePair, whole="disparity"),
}
