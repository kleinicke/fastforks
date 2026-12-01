"""TIPSv2 variant `params` (no torch: the MLX runner reads them without importing `model`)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Variant `params`."""

    arch: str  # "vitb" or "vitl"
    fp16_accumulate: bool  # portable: cuBLAS fp16 accumulation in the GEMMs (option)
    stream: bool = False
