"""GroupNorm and SiLU with tile statistics and one activation write."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {"tile_moments": "ppiili", "group_moments": "ppilf", "normalize_silu": "pppppiill"}
SIGNATURES["affine_silu_h"] = "ppppilll"
SIGNATURES["normalize_silu8"] = "pppppiill"
SIGNATURES["rows_moments"] = "ppiilii"
SIGNATURES["rows_finish"] = "ppiiilf"
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_TILE = 2048  # elements per statistics tile (TILE in group_silu.cu)
_ROWS_MAX_CHANNELS, _ROWS_MAX_GROUPS = 2048, 256  # limits of rows_moments (shared memory, threads)


def group_stats(x: torch.Tensor, groups: int, eps: float) -> torch.Tensor:
    """`[n * groups, 2]` fp32 (mean, rstd) of a channels-last fp16 map per (sample, group)."""
    n, c, h, w = x.shape
    width, spatial = c // groups, h * w
    if (
        c % 8 == 0
        and c <= _ROWS_MAX_CHANNELS
        and groups <= _ROWS_MAX_GROUPS
        and x.data_ptr() % 16 == 0
        and x.stride(0) == spatial * c
    ):
        # eight channels per thread, whole pixels per warp (the narrow group slices of `tile_moments` re-read every
        # cache line once per group); any group width
        v = c // 8
        r = max(1, 256 // v)
        rows = max(16 * r, 64)
        blocks = -(-spatial // rows)
        moments = x.new_empty((n * groups, blocks, 2), dtype=torch.float32)
        stats = x.new_empty((n * groups, 2), dtype=torch.float32)
        lib = load(x.device)
        lib.launch("rows_moments", (blocks, n, 1), (v * r, 1, 1), x, moments, c, width, spatial, rows, blocks)
        lib.launch("rows_finish", (n * groups, 1, 1), (256, 1, 1), moments, stats, blocks, rows, width, spatial, eps)
        return stats
    tiles = -(-(width * spatial) // _TILE)
    moments = x.new_empty((n * groups, tiles, 2), dtype=torch.float32)
    stats = x.new_empty((n * groups, 2), dtype=torch.float32)
    lib = load(x.device)
    lib.launch("tile_moments", (tiles, n * groups, 1), (256, 1, 1), x, moments, c, width, spatial, tiles)
    lib.launch("group_moments", (n * groups, 1, 1), (256, 1, 1), moments, stats, tiles, spatial * width, eps)
    return stats


def group_silu(norm: torch.nn.GroupNorm, x: torch.Tensor, *, inplace: bool) -> torch.Tensor:
    """Apply a channels-last fp16 GroupNorm and SiLU, optionally overwriting the input after both reductions."""
    _, c, h, w = x.shape
    g = norm.num_groups
    if (
        norm.weight is None
        or norm.bias is None
        or norm.num_channels != c
        or c % g
        or not x.is_contiguous(memory_format=torch.channels_last)
        or x.dtype != torch.float16
        or any(v.device != x.device or v.dtype != x.dtype or not v.is_contiguous() for v in (norm.weight, norm.bias))
    ):
        msg = "Expected channels-last fp16 activations and matching contiguous fp16 GroupNorm weights and bias"
        raise ValueError(msg)
    width, spatial = c // g, h * w
    stats = group_stats(x, g, norm.eps)
    lib = load(x.device)
    out = x if inplace else torch.empty_like(x)
    if (
        c % 8 == 0
        and all(t.data_ptr() % 16 == 0 for t in (x, out, norm.weight, norm.bias))
        and x.stride(0) == spatial * c
    ):
        count = x.numel() // 8
        lib.launch("normalize_silu8", *linear(count), x, out, stats, norm.weight, norm.bias, c, width, spatial, count)
        return out
    lib.launch(
        "normalize_silu", *linear(x.numel()), x, out, stats, norm.weight, norm.bias, c, width, spatial, x.numel()
    )
    return out


def affine_silu(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, *, inplace: bool = False
) -> torch.Tensor | None:
    """Fuse the half-rounded affine and SiLU, optionally reusing an owned contiguous NHWC map."""
    b, c, h, w = x.shape
    if (
        not x.is_cuda
        or x.dtype != torch.float16
        or c % 8
        or x.stride()[1:] != (1, c * w, c)
        or (inplace and not x.is_contiguous(memory_format=torch.channels_last))
        or any(t.data_ptr() % 16 for t in (x, scale, shift))
        or x.stride(0) % 8
        or any(
            t.shape != (b, c, 1, 1) or t.device != x.device or t.dtype != x.dtype or not t.is_contiguous()
            for t in (scale, shift)
        )
    ):
        return None
    out = x if inplace else torch.empty_like(x, memory_format=torch.channels_last)
    count = x.numel() // 8
    load(x.device).launch("affine_silu_h", *linear(count), x, scale, shift, out, c, h * w, x.stride(0), count)
    return out
