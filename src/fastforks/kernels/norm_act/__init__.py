"""Channels-last fp16 GroupNorm + SiLU apply, a fixed channel pack per thread (same bits as `group_silu`).

Unpublished and gated: runners use it when the card lists `norm_act`; inputs outside its limits (channels % 8, at most
2048 channels, 16-byte alignment) go to `group_silu`.
"""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library
from fastforks.kernels import group_silu as _gs

SIGNATURES = {"gn_silu_cl": "pppppiii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_MAX_CHANNELS = 2048  # 256 packs: one pixel per 256-thread block


def _grid(x: torch.Tensor) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """`packs * r` threads (r pixels of all channel packs) per block.

    8 blocks per SM over the batch while the map fits in L2 (longer-lived threads amortise the factor loads), 64 for
    DRAM-bound maps (more loads in flight).
    """
    n, c, h, w = x.shape
    r = max(1, 256 // (c // 8))
    p = torch.cuda.get_device_properties(x.device)
    per_sm = 8 if x.numel() * 2 < p.L2_cache_size else 64
    return (max(1, min(-(-h * w // r), per_sm * p.multi_processor_count // n)), n, 1), (c // 8 * r, 1, 1)


def _fits(x: torch.Tensor, *tensors: torch.Tensor) -> bool:
    c = x.shape[1]
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and c % 8 == 0
        and c <= _MAX_CHANNELS
        and x[0].numel() < 2**31
        and all(t.data_ptr() % 16 == 0 for t in (x, *tensors))
    )


def group_silu(norm: torch.nn.GroupNorm, x: torch.Tensor, *, inplace: bool) -> torch.Tensor:
    """`group_silu.group_silu(norm, x, inplace=inplace)`, same bits."""
    _, c, h, w = x.shape
    if (
        norm.weight is None
        or norm.bias is None
        or norm.num_channels != c
        or c % norm.num_groups
        or not x.is_contiguous(memory_format=torch.channels_last)
        or not _fits(x, norm.weight, norm.bias)
        or any(v.device != x.device or v.dtype != x.dtype or not v.is_contiguous() for v in (norm.weight, norm.bias))
    ):
        return _gs.group_silu(norm, x, inplace=inplace)
    stats = _gs.group_stats(x, norm.num_groups, norm.eps)
    out = x if inplace else torch.empty_like(x)
    args = (x, out, stats, norm.weight, norm.bias, c, c // norm.num_groups, h * w)
    load(x.device).launch("gn_silu_cl", *_grid(x), *args)
    return out
