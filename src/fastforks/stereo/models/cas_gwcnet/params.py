"""Cas-GwcNet options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass

# Cost volumes are stored times VOL_SCALE (see `model.py`)
VOL_SCALE = 1.0 / 16


@dataclass(frozen=True)
class Params:
    """Architecture of a variant (card `[params]` + variant `params`)."""

    arch: str  # "gc": group-wise correlation + concatenation volume (`gwcnet`); "c": concatenation only (`gwcnet-c`)
    max_disp: int
    ndisps: list[int]
    disp_interval: list[float]
    base_channels: list[int]
    ns_size: int
    cuda_graphs: bool
