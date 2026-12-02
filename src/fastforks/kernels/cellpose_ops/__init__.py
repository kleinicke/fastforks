"""Cellpose-SAM fp16 kernels: the relative-position attention operands of a 32 x 32 token grid in one pass.

`aug_prep` builds the `augmented` SDPA operands of `shared.sam_attention` (head dim 64 + 32 + 32 = 128) straight from
the packed qkv projection: the bias becomes part of the dot product, so cuDNN attention runs without a dense mask.
"""

from pathlib import Path

import torch

from fastforks._core.kernels import CubinModule, cubin_library

SIGNATURES = {"aug_prep": "ppppppi"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

SIDE = 32  # token grid side the kernel is built for
HEAD_DIM = 64


def rel_tables(rh: torch.Tensor, rw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`get_rel_pos` tables `[32, 32, 64]` (query, key, channel) -> the kernel's `[32, 64, 32]` order, fp16."""
    if rh.shape != (SIDE, SIDE, HEAD_DIM) or rw.shape != rh.shape:
        msg = f"aug_prep needs [{SIDE}, {SIDE}, {HEAD_DIM}] relative-position tables, not {tuple(rh.shape)}"
        raise ValueError(msg)
    return rh.half().transpose(1, 2).contiguous(), rw.half().transpose(1, 2).contiguous()


def aug_prep(
    lib: CubinModule, qkv: torch.Tensor, heads: int, rht: torch.Tensor, rwt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packed fp16 qkv `[B, 1024, 3 heads 64]` -> `qa`, `ka` `[B, heads, 1024, 128]` and `v` `[B, heads, 1024, 64]`.

    Attention over them with `scale=1` is upstream's `softmax(q k^T / 8 + rel_h + rel_w) v`.
    """
    b, n, c3 = qkv.shape
    if n != SIDE * SIDE or c3 != 3 * heads * HEAD_DIM or qkv.dtype != torch.float16 or not qkv.is_contiguous():
        msg = f"aug_prep: needs a contiguous fp16 [B, {SIDE**2}, {3 * heads * HEAD_DIM}] qkv, got {tuple(qkv.shape)}"
        raise ValueError(msg)
    qa = qkv.new_empty(b, heads, n, HEAD_DIM + 2 * SIDE)
    ka = torch.empty_like(qa)
    v = qkv.new_empty(b, heads, n, HEAD_DIM)
    lib.launch("aug_prep", (b * n, 1, 1), (32 * min(heads, 16), 1, 1), qkv, rht, rwt, qa, ka, v, heads)
    return qa, ka, v
