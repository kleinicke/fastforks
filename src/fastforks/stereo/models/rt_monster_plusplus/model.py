"""RT-MonSter++ runner: weights -> network and the portable forward pass."""

from __future__ import annotations

import types
from typing import TYPE_CHECKING

from fastforks.kernels import cudnn_hacc
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache
from fastforks.stereo._runner import Crop, Forward, Runner, crop, pad_widths

from .net.inference import forward_fast, prepare
from .net.monster import Monster
from .params import Params

if TYPE_CHECKING:
    import torch

    from fastforks.stereo._runner import Context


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
    """Our kernels: the portable fp16 path with the fp16 DINOv2 and the convs on the fused kernels.

    The 4th call at a small shape (<= `_GRAPH_PIXELS`) captures a CUDA graph of the forward; later calls at it
    replay the graph (31 vs 41 ms at 375x1242, ~1.1 GB more reserved memory until `release_graphs()`). Input scaling and
    padding are part of the kernels (`io = "raw"`).
    """

    io = "raw"
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network and load the kernels."""
        super().__init__(ctx)
        from .kernels.inference import forward_kernels, prepare_kernels  # noqa: PLC0415 - needs the kernel libraries

        net, io = prepare_kernels(_net(ctx), ctx.device), ctx.io
        self.net = net

        def forward(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:  # not `self`: no cycle, freed by `del`
            h, w = left.shape[-2:]
            pads = pad_widths(h, w, io)
            return crop(forward_kernels(net, left, right, pads), Crop(pads[2], pads[0], h, w))

        self._forward = forward
        self._cache = (
            GraphCache(
                forward,
                graphs=_GRAPHS,
                capture_after=cudnn_hacc.capture_after(),
            )
            if ctx.params.cuda_graphs and ctx.device.type == "cuda"
            else None
        )

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a raw `[0, 1]` pair."""
        if self._cache is not None and left.shape[0] * left.shape[-2] * left.shape[-1] <= _GRAPH_PIXELS:
            key = (left.device, left.dtype, right.dtype, tuple(left.shape), tuple(right.shape))
            out = self._cache.run(key, left, right)
            if out is not None:
                return {"disparity": out}
        elif self._cache is not None and self._cache.graphs:  # a GPU-bound input: no small shape's pool next to it
            self._cache.release()
        return {"disparity": self._forward(left, right)}


class _OnePair(Portable):
    """Portable for the MLX port: one pair per call, as before batching (not measured on Apple GPUs)."""

    batch = 1


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(_OnePair, whole="disparity"),
    "kernels_mlx": mlx_wrap.port(_OnePair, whole="disparity"),
}
