"""GIMM-VFI's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` + `[options]`."""

    iters: int  # RAFT iterations (upstream `raft_iter`)
    ds_factor: float  # scale of the flow estimation (upstream `--ds-factor`)
    cuda_graphs: bool  # kernels: replay the whole call from a CUDA graph for small inputs (`GRAPH_PIXELS`)
