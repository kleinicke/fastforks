"""Hole filling of small maps (Any2Full's depth patches): all steps in one launch, a block per map.

PyTorch runs about ten passes over all maps per step.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"patch_fill": "pppii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
SIDE = 14  # of the largest map


def fill(heat: torch.Tensor, valid: torch.Tensor, steps: int) -> torch.Tensor:
    """`heat` `[N, 1, G, G]` (float32); each step gives the cells next to `valid` ones their 3x3 neighbours' mean."""
    g = heat.shape[-1]
    if heat.dtype is not torch.float32 or valid.dtype is not torch.bool or heat.shape != valid.shape:
        msg = "Expected float32 maps and a mask of their shape"
        raise ValueError(msg)
    if g > SIDE or heat.shape[1:] != (1, g, g):
        msg = f"Expected maps [N, 1, G, G] with G <= {SIDE}, got {tuple(heat.shape)}"
        raise ValueError(msg)
    out = torch.empty_like(heat, memory_format=torch.contiguous_format)
    if out.numel():
        args = heat.contiguous(), valid.contiguous(), out, g, steps
        load(heat.device).launch("patch_fill", (len(heat), 1, 1), (256, 1, 1), *args)
    return out
