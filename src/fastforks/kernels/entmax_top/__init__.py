"""Sorted top-512 of float32 rows for FlexGlue's 1.5-entmax readout, in the bits of `torch.topk` and the float32 ops.

The readout takes `scores.topk(512)` of `[N, h * w]` logits (a radix select, a sort and a gather, ~0.7 ms for 2048 rows
of 4096), scales the values by the head's temperature and shifts them by their maximum. Here one block per row selects
with a radix pass per byte, sorts the 512 keys in shared memory and writes the shifted values, the maximum and its
index.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"entmax_top512_4k": "pipppp", "entmax_top512_8k": "pipppp"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
K = 512
MAX_LEN = 8192


def top512(scores: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(v * scale - vmax) / 2` of the sorted top 512 `v` of each row, `vmax` and the index of the first maximum.

    `scores`: contiguous float32 CUDA `[..., L]`, 512 < L <= 8192; `scale`: a float32 scalar tensor on the same device.
    Returns `[..., 512]`, `[..., 1]`, `[..., 1]` (int64), the bits of `torch.topk(scores, 512)` followed by the float32
    `topv * scale`, `(topv - topv[..., :1]) / 2` and `topi[..., :1]`.
    """
    n = scores.shape[-1]
    if (
        not K < n <= MAX_LEN
        or scores.dtype != torch.float32
        or not scores.is_cuda
        or not scores.is_contiguous()
        or scale.dtype != torch.float32
        or scale.numel() != 1
        or scale.device != scores.device
    ):
        msg = "entmax_top.top512: contiguous float32 CUDA [..., L] scores, 512 < L <= 8192, and a float32 scalar scale"
        raise ValueError(msg)
    lead = scores.shape[:-1]
    ys = scores.new_empty(*lead, K)
    vmax = scores.new_empty(*lead, 1)
    index = torch.empty(*lead, 1, dtype=torch.int64, device=scores.device)
    rows = ys.numel() // K
    if rows:
        name = "entmax_top512_4k" if n <= MAX_LEN // 2 else "entmax_top512_8k"
        load(scores.device).launch(name, (rows, 1, 1), (256, 1, 1), scores, n, scale.contiguous(), ys, vmax, index)
    return ys, vmax, index
