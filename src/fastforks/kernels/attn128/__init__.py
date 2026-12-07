"""attn128: unmasked flash attention for head dim 128, fp16 in / out, fp32 scores and softmax.

`softmax(q k^T / sqrt(128)) v` in one pass over 64-key tiles. Each tile's `P V` partial runs as fp16-accumulate mma
from zero and is added to the fp32 output (twice the fp32-accumulate mma rate on GeForce GPUs; PyTorch's flash
kernel accumulates `P V` in fp32). The inputs are strided `[BH, L, 128]` views, e.g. the
`[L, B * nH, 128]` projections of `nn.MultiheadAttention` transposed, so no copies are made.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

HEAD_DIM = 128
KERNEL = "attn128_hacc"
SIGNATURES = {KERNEL: "pppp" + "ii" + "iiiiiiii" + "f"}  # q k v o, Lq Lk, (batch, row) strides, scale
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_SCALE_LOG2 = math.log2(math.e) / math.sqrt(HEAD_DIM)
_LIMIT = 2**31


def _ok(t: torch.Tensor) -> bool:
    s = t.stride()
    return (
        t.dim() == 3  # noqa: PLR2004
        and t.shape[2] == HEAD_DIM
        and t.dtype == torch.float16
        and t.is_cuda
        and s[2] == 1
        and s[0] % 8 == 0
        and s[1] % 8 == 0
        and t.data_ptr() % 16 == 0
        and max(s[0] * t.shape[0], s[1] * t.shape[1]) < _LIMIT
    )


def supported(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Whether `attention` takes these fp16 CUDA `[BH, L, 128]` views (unit last stride, 16-byte rows)."""
    return (
        all(_ok(t) for t in (q, k, v))
        and q.shape[0] == k.shape[0] == v.shape[0]
        and k.shape[1] == v.shape[1] > 0
        and q.shape[1] > 0
    )


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """`[BH, Lq, 128]` attention output (a transposed view of a contiguous `[Lq, BH, 128]`) of `supported` views."""
    if not supported(q, k, v):
        msg = "attn128: q, k, v must be fp16 CUDA [BH, L, 128] views with a unit last stride and 16-byte rows"
        raise ValueError(msg)
    bh, lq = q.shape[:2]
    o = q.new_empty((lq, bh, HEAD_DIM)).transpose(0, 1)
    qs, ks, vs, os_ = q.stride(), k.stride(), v.stride(), o.stride()
    load(q.device).launch(
        KERNEL, ((lq + 63) // 64, bh, 1), (128, 1, 1), q, k, v, o, lq, k.shape[1],
        qs[0], qs[1], ks[0], ks[1], vs[0], vs[1], os_[0], os_[1], _SCALE_LOG2,
    )  # fmt: skip
    return o
