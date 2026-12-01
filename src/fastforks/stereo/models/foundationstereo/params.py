"""FoundationStereo options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Architecture (card `[params]` + variant `params`) and load options (card `[options]`)."""

    max_disp: int
    encoder: str  # "vitl" or "vits"
    iters: int
