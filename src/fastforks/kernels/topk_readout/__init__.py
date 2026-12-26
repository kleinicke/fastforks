"""The top-30 softmax readout of a video memory (XMem, Cutie, MatAnyone) in one pass over the scores.

`torch.topk` over `[2048, 48960]` scores, the softmax, its scatter into a dense affinity and the product with the values
read and write that map about ten times.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"top30_64k": "pppiii", "top30": "pppiii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
K = 30
_THREADS = 256


def readout(scores: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """`softmax(top 30 of each row of scores) @ values`: fp16 `[Q, L]` and `[N, C]` -> `[Q, C]`, float32 inside.

    `L` is `N` rounded up to a multiple of 8, the padding is ignored; N >= 30, C even. Equal scores: the first tokens.
    """
    q, width = scores.shape
    n, c = values.shape
    if (
        n < K
        or width != n + -n % 8
        or c % 2
        or any(t.dtype != torch.float16 or not t.is_cuda or not t.is_contiguous() for t in (scores, values))
        or scores.data_ptr() % 16
        or values.device != scores.device
    ):
        msg = f"topk_readout: fp16 CUDA scores [Q, 8 i] and values [N >= {K}, 2 j], got {scores.shape}, {values.shape}"
        raise ValueError(msg)
    out = scores.new_empty(q, c)
    name = "top30_64k" if n <= 1 << 16 else "top30"
    if q:
        load(scores.device).launch(name, (q, 1, 1), (_THREADS, 1, 1), scores, values, out, n, width, c)
    return out
