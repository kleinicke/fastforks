"""CodeFormer's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + `[options]` (`inference_codeformer.py`'s network and call)."""

    scale: int  # 1: the restored face has the input's size
    size: int  # 512: the aligned face crop (the transformer's 16 x 16 position embedding)
    fidelity: float  # w (load option): 0.5 by default (upstream default)
    key: str  # checkpoint key ("params_ema")
    cuda_graphs: bool  # kernels: replay the network from a CUDA graph
