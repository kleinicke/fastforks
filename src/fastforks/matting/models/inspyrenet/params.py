"""InSPyReNet options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Params:
    """Card `[params]`, variant `params` and model options.

    Attributes:
        size: Network input side (square; transparent-background's `base_size`).
        cuda_graph_policy: CUDA graph capture for repeated network inputs.
        cuda_graph_on_linux: Whether auto captures on Linux for this variant.
    """

    size: int
    cuda_graph_policy: Literal["auto", "on", "off"]
    cuda_graph_on_linux: bool
