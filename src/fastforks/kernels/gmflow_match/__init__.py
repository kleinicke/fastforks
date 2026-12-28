"""Global matching in one pass, without storing the `[N, M]` scores (`match.cu`)."""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

CHANNELS = 128  # fixed: the kernel's feature width
_ROWS = 128  # fixed: query rows per block
_SMEM = 128 * 128 * 2 + 4 * 64 * 32 * 2  # fixed: a block's queries and four 32-channel stages of 64 keys
SIGNATURES = {"match_half": "ppppiif"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def expected_match(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """`softmax(query @ key^T / sqrt(128)) @ value` for `[B, N, 128]`, `[B, M, 128]` and `[B, M, 2]` on CUDA.

    The features are rounded to float16; the sums, the softmax, `value` and the result are float32.
    """
    b, n, m = query.shape[0], query.shape[1], key.shape[1]
    q, k = (x.to(torch.float16, memory_format=torch.contiguous_format).contiguous() for x in (query, key))
    out = value.new_empty((b, n, 2))
    grid = (-(-n // _ROWS), b, 1)
    args = (q, k, value.contiguous(), out, n, m, CHANNELS**-0.5)
    if torch.version.hip:  # match.hip.cu: shared memory of a fixed size
        load(query.device).launch("match_half", grid, (_ROWS, 1, 1), *args)
    else:
        load(query.device).launch("match_half", grid, (256, 1, 1), *args, smem=_SMEM)
    return out
