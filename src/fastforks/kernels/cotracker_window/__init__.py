"""CoTracker3's feature windows with 16-byte loads (`window.cu`), the same values as `cotracker_corr.window`."""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks._core.kernels import cubin_library, linear

# p: pointer, i: int32, l: int64 (must match the extern "C" kernel in window.cu)
SIGNATURES = {"gather8": "pppppiiiil"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_WINDOW = 8


def window(feat: torch.Tensor, frames: torch.Tensor, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`cotracker_corr.window` (inputs as it checks them); None if unavailable or the channels are not 8-aligned."""
    time, height, width, channels = feat.shape
    feat = feat.contiguous()
    if channels % 8 or feat.data_ptr() % 16:
        return None
    try:
        lib = load(feat.device)
    except KernelUnavailableError:
        return None
    out = feat.new_empty((*frames.shape, _WINDOW, _WINDOW, channels))
    fraction = torch.empty_like(coords, memory_format=torch.contiguous_format)
    count = out.numel() // 8
    if count:
        lib.launch(
            "gather8", *linear(count), feat, frames.contiguous(), coords.contiguous(), out, fraction,
            time, height, width, channels, count,
        )  # fmt: skip
    return out, fraction
