"""Cellpose-SAM's torch-free constants and card options (shared by the torch and MLX runners)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PATCH = 8  # fixed: upstream CPSAM ps
TILE = 256  # fixed: upstream bsize for the SAM backbone
TOKENS = TILE // PATCH
DIM, DEPTH, HEADS, NECK = 1024, 24, 16, 256  # fixed: SAM ViT-L
NOUT = 3
BATCH = 8  # fixed: upstream eval batch_size (tiles per network call)
OVERLAP = 0.1  # fixed: upstream tile_overlap
NITER = 200  # fixed: upstream niter (no diameter rescale)
MAX_SIZE_FRACTION = 0.4  # fixed: upstream max_size_fraction
SEED_MIN = 10  # fixed: upstream get_masks_torch, end points of a seed bin
GROW_MIN = 2  # fixed: upstream get_masks_torch, end points of a bin a seed grows into
QC_FLOAT64_MAX = 4e7  # fixed: upstream masks_to_flows_gpu uses float32 above this many pixels
FILL_CHUNK = 1 << 24  # crop pixels per hole-filling pass


@dataclass(frozen=True)
class Params:
    """Card `[options]` (upstream `eval` arguments)."""

    flow_threshold: float  # max mean squared flow error of a mask; 0: no flow QC
    cellprob_threshold: float  # foreground: cell-probability logit above this
    min_size: int  # masks with fewer pixels are dropped; 0: none
    score_threshold: float  # minimum mean cell probability of a mask


def pads(n: int) -> tuple[int, int]:
    """Upstream `get_pad_yx(div=16, extra=1, min_size=256)` along one axis."""
    extra = 16 * math.ceil(n / 16) - n if n >= TILE else max(0, TILE - n - 16)
    return 8 + extra // 2, 8 + extra - extra // 2


def starts(n: int) -> list[int]:
    """Tile starts along a padded axis (upstream `make_tiles`, no augmentation)."""
    k = 1 if n <= TILE else math.ceil((1.0 + 2 * OVERLAP) * n / TILE)
    return np.linspace(0, n - TILE, k).astype(int).tolist()
