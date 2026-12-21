"""Common host-side geometry checks and tile selection for the fused CUDA matrix multiplications."""

from __future__ import annotations

import functools

import torch

from fastforks._core.kernels import integrated_gemm_cfg


def row_stride(t: torch.Tensor, m: int, n: int, what: str, library: str) -> int:
    """Leading stride of an fp16 matrix after flattening to [m, n], without a view for packed rows."""
    if t.dtype != torch.float16 or t.stride(-1) != 1 or t.numel() != m * n:
        msg = f"{library}: {what} must be fp16 [{m}, {n}] with contiguous rows, got {tuple(t.shape)} {t.dtype}"
        raise ValueError(msg)
    if t.is_contiguous():
        return n
    if t.ndim == 2 and t.shape[1] == n:  # noqa: PLR2004 - [m, n] with strided rows (a column slice): no view
        return t.stride(0)
    try:
        return t.view(m, n).stride(0)
    except RuntimeError:
        msg = f"{library}: {what} rows are not evenly strided: {tuple(t.shape)} / {t.stride()}"
        raise ValueError(msg) from None


def _consumer_tile(rows: int, n: int, k: int, sms: int, default: int) -> int:
    """Compare waves of 128x128 and 128x64 blocks on half-rate GeForce GPUs (measured on the 36-SM SM120).

    A 64-wide block avoids a mostly empty last column for narrow projections. For larger
    projections it has to save enough of the last wave to offset its lower throughput.
    Above five waves that saving no longer consistently pays. Every tile reduces K in
    the same order. See docs/plans/datacenter-tuning.md for the sweep.
    """
    if n <= 64:  # noqa: PLR2004 - one narrow column
        return 2
    if n < 448 or n % 64 or k < 768 or (n % 128 and k < 2 * n):  # noqa: PLR2004 - measured range
        return default
    waves = (rows * ((n + 127) // 128) + sms - 1) // sms
    narrow = (rows * (n // 64) + sms - 1) // sms
    if default == 0 and waves <= 5 and 3 * narrow <= 5 * waves:  # noqa: PLR2004 - allow for the throughput gap
        return 2
    if default == 2 and k >= 1024 and (waves, narrow) == (2, 4):  # noqa: PLR2004 - no wave saving
        return 0
    return default


@functools.lru_cache(maxsize=256)
def gemm_tile(  # noqa: PLR0913 - matrix dimensions and device traits
    m: int,
    n: int,
    k: int,
    sms: int,
    *,
    integrated: bool,
    full_rate: bool,
    wide: bool = True,
    capability: tuple[int, int] | None = None,
) -> int:
    """Common CUTLASS fp16 tile indices. Cache integer geometry only, never tensor or device handles."""
    if integrated:
        return integrated_gemm_cfg(m, n, sms, k)
    tiles_m = -(-m // 128)
    if full_rate and wide and k >= 1024 and tiles_m * -(-n // 256) >= 4 * sms:  # noqa: PLR2004 - deep GEMMs
        return 4
    if tiles_m * -(-n // 64) < sms:
        return 3
    default = 0 if tiles_m * -(-n // 128) >= 2 * sms else 2
    # The choice follows wave counts, so it carries to every GeForce from Ampere on and to any SM count.
    if capability is not None and capability >= (8, 6) and not full_rate:
        return _consumer_tile(tiles_m, n, k, sms, default)
    return default
