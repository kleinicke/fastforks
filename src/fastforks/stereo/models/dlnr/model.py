"""DLNR runner: weights -> network and the portable forward pass."""

from __future__ import annotations

import types
from typing import TYPE_CHECKING

from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import TunableStereoGraph
from fastforks.stereo._runner import Forward, Runner

from .net.dlnr import DLNR
from .net.inference import forward, normalize_pair, predict_flow, prepare, refine
from .params import Params

if TYPE_CHECKING:
    import torch

    from fastforks.stereo._runner import Context


def _args() -> types.SimpleNamespace:
    """Upstream evaluate_stereo.py defaults (the architecture part)."""
    return types.SimpleNamespace(hidden_dims=[128] * 3, corr_levels=4, corr_radius=4, n_downsample=2, n_gru_layers=3)


def _skeleton() -> DLNR:
    return DLNR(_args()).eval()


def _net(ctx: Context) -> DLNR:
    net = _skeleton()
    net.load_state_dict(ctx.state_dict())
    return net.to(ctx.device)


class Portable(TunableStereoGraph, Runner):
    """Plain PyTorch: fp16 NHWC (CUDA) or fp32, merged LSTM gates, NHWC Restormer blocks, gather correlation lookup."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = prepare(_net(ctx), half=ctx.dtype == "float16")

    def _run(self, net: DLNR, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return forward(net, left, right, self.ctx.params.iters)

    def _forward_pair(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"flow": predict_flow(self.net, left, right, self.ctx.params.iters)}

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Decide whether to refine each prediction outside the graph."""
        i1, i2 = normalize_pair(left, right)
        flow = self._run_pair(i1, i2)["flow"]
        return {"disparity": -refine(self.net, flow, i1, i2)[:, 0]}

    def module(self) -> torch.nn.Module:
        """The network; returns the disparity."""
        return Forward(self.net, self._run)


class Kernels(TunableStereoGraph, Runner):
    """Our kernels: fp16-accumulate / CUTLASS convs with fused epilogues (incl. the LSTM gates), raft correlation."""

    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network and the kernel state."""
        super().__init__(ctx)
        from .kernels.inference import predict_flow, prepare_kernels, refine  # noqa: PLC0415 - needs the kernel libraries

        net = DLNR(_args())
        net.load_state_dict(ctx.state_dict())
        self.net = net.to(ctx.device)
        self.k = prepare_kernels(self.net, ctx.device)
        self._forward = predict_flow
        self._refine = refine

    def _forward_pair(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"flow": self._forward(self.net, self.k, left, right, self.ctx.params.iters)}

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Decide whether to refine each prediction outside the graph."""
        i1, i2 = normalize_pair(left, right)
        flow = self._run_pair(i1, i2)["flow"]
        return {"disparity": -self._refine(self.net, flow, i1, i2)[:, 0]}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, whole="disparity", cache_mb=1024)}
