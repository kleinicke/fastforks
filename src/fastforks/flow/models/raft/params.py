"""RAFT options (card `[params]` and `[options]`): no PyTorch, so the MLX runner reads them too."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Params:
    """Card `[params]` and `[options]`."""

    size: Literal["large", "small"]  # torchvision raft_large / raft_small
    iters: int  # flow updates (torchvision's `num_flow_updates`)
    corr: Literal["auto", "volume", "window"]  # option: portable correlation lookups (see net.RAFT.corr)
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes
