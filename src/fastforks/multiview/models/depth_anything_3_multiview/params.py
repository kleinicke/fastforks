"""Depth Anything 3 multi-view load options and network size (read without PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass

from fastforks.depth.models.depth_anything_3.params import PATCH, Arch, network_size

__all__ = ["PATCH", "Params", "network_size"]


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    arch: Arch
    long_side: int  # longer side of the network input before rounding to multiples of 14
