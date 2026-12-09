"""`resize_cat` with one 16-byte channel pack per thread and per-pixel coordinates (same bits).

Unpublished and gated: decoders use it when the card lists `resize_cat_px`; inputs outside its limits (channels % 8,
16-byte alignment, at most 1024 channel packs) go to `resize_cat`.
"""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library
from fastforks.kernels import resize_cat as _rc

SIGNATURES = {"resize_cat8": "pppiiiiii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def resize_cat(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    """`resize_cat.resize_cat(x, skip)`, same bits."""
    n, c, h, w = x.shape
    b, k, oh, ow = skip.shape
    packs = (c + k) // 8
    if not (
        n == b
        and c % 8 == 0
        and k % 8 == 0
        and packs <= 1024  # noqa: PLR2004 - one block holds a pixel's packs
        and oh <= 65535  # noqa: PLR2004 - grid.y
        and n <= 65535  # noqa: PLR2004 - grid.z
        and x.numel() > 0
        and skip.numel() > 0
        and x.is_cuda
        and x.dtype == torch.float16
        and skip.dtype == x.dtype
        and skip.device == x.device
        and x.is_contiguous(memory_format=torch.channels_last)
        and skip.is_contiguous(memory_format=torch.channels_last)
        and x.data_ptr() % 16 == 0
        and skip.data_ptr() % 16 == 0
    ):
        return _rc.resize_cat(x, skip)
    out = torch.empty((n, c + k, oh, ow), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    rows = max(1, 256 // packs)  # output pixels per block, all their channel packs
    args = (x, skip, out, h, w, oh, ow, c // 8, k // 8)
    load(x.device).launch("resize_cat8", (-(-ow // rows), oh, n), (rows * packs, 1, 1), *args)
    return out
