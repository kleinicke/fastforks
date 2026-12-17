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
    try:
        return t.view(m, n).stride(0)
    except RuntimeError:
        msg = f"{library}: {what} rows are not evenly strided: {tuple(t.shape)} / {t.stride()}"
        raise ValueError(msg) from None


@functools.lru_cache(maxsize=256)
def gemm_tile(  # noqa: PLR0913 - matrix dimensions and device traits
    m: int, n: int, k: int, sms: int, *, integrated: bool, full_rate: bool, wide: bool = True
) -> int:
    """Common CUTLASS fp16 tile indices. Cache integer geometry only, never tensor or device handles."""
    if integrated:
        return integrated_gemm_cfg(m, n, sms, k)
    tiles_m = -(-m // 128)
    if full_rate and wide and k >= 1024 and tiles_m * -(-n // 256) >= 4 * sms:  # noqa: PLR2004 - deep GEMMs
        return 4
    if tiles_m * -(-n // 128) >= 2 * sms:
        return 0
    return 2 if tiles_m * -(-n // 64) >= sms else 3
