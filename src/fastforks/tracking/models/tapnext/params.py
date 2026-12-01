"""TAPNext card `[params]`, importable without PyTorch."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]`."""

    cuda_graphs: bool  # kernels: replay every frame after the first from a CUDA graph (option)
