"""Bilinear decoder upsampling and skip concatenation into one channels-last tensor."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = dict.fromkeys(("resize_cat8", "resize_cat2"), "pppiiiiii")
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

_BLOCK, _GRID = 1024, 65535  # CUDA's limits: threads of a block (here the channel packs of a pixel), blocks in y and z


def resize_cat(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    """`cat([interpolate(x, the skip's size, mode="bilinear"), skip], 1)` of fp16 maps with even numbers of channels."""
    n, c, h, w = x.shape
    b, k, oh, ow = skip.shape
    if n != b or c % 2 or k % 2 or x.dtype != torch.float16 or skip.dtype != x.dtype or x.device != skip.device:
        msg = "Expected two fp16 feature maps with equal batch size, even channel widths and a common CUDA device"
        raise ValueError(msg)
    x = x.contiguous(memory_format=torch.channels_last)
    skip = skip.contiguous(memory_format=torch.channels_last)
    align = x.data_ptr() | skip.data_ptr()
    v = 8 if c % 8 == k % 8 == align % 16 == 0 else 2  # channels per thread
    packs = (c + k) // v
    if align % 4 or packs > _BLOCK or max(n, oh) > _GRID:
        msg = f"resize_cat: no kernel for maps of {tuple(x.shape)} and {tuple(skip.shape)} at this alignment"
        raise ValueError(msg)
    out = torch.empty((n, c + k, oh, ow), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    rows = max(1, 256 // packs)  # output pixels per block
    grid, block = (-(-ow // rows), oh, n), (rows * packs, 1, 1)
    load(x.device).launch(f"resize_cat{v}", grid, block, x, skip, out, h, w, oh, ow, c // v, k // v)
    return out
