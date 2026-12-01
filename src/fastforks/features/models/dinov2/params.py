"""DINOv2 variant parameters (torch-free: the MLX runners import them)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Variant `params`."""

    arch: str  # "vits", "vitb", "vitl" or "vitg"
    registers: int  # 0 or 4
    fp16_accumulate: bool  # portable: cuBLAS fp16 accumulation in the GEMMs (option)
    stream: bool = False
