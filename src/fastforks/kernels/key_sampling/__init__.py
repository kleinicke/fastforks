"""Sampled attention between many tokens: nearest cluster centre, systematic key sampling per cluster, attention.

Used by `multiview.models.loopmap.sampled`, which describes the method. All tensors are one head's.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch

from fastforks._core.kernels import cubin_library


class Views(NamedTuple):
    """Tokens per view and how many of them, the first ones, every cluster reads."""

    tokens: int
    special: int


SIGNATURES = {
    "nearest": "ppppii",
    "measure": "pppiii",
    "draw": "ppppppp" + "iiiii",
    "attend": "pppppppppppp" + "llll" + "i",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def nearest(scores: torch.Tensor, half: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The largest `scores - half` of each column of fp16 `[C, N]` scores, fp32, and its row, int32."""
    c, n = scores.shape
    best, index = half.new_empty(n), half.new_empty(n, dtype=torch.int32)
    load(scores.device).launch("nearest", (-(-n // 256), 1, 1), (256, 1, 1), scores, half, best, index, c, n)
    return best, index


def measure(scores: torch.Tensor, t: torch.Tensor, views: Views) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row of fp16 `[C, N]` scores: the keys with `exp(score - t) >= 1`, the sum of the others."""
    c, n = scores.shape
    out = t.new_empty((c, 2))
    load(scores.device).launch("measure", (c, 1, 1), (128, 1, 1), scores, t, out, n, *views)
    return out[:, 0], out[:, 1]


def draw(
    scores: torch.Tensor, t: torch.Tensor, start: torch.Tensor, views: Views, slots: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw keys with the probabilities `min(1, exp(score - t))`, then list the special ones, in at most `slots`.

    `start`: each row's offset of the systematic sampling, 1 to 2**22 - 1, int32.
    Returns the keys' indices and `-log2` probabilities `[C, slots]`, the gaps `[C, N]` (probability - drawn, 0 for
    certain keys) and `[C, 3]`: keys in the list, how many of them were not certain, the sum of the gaps.
    """
    c, n = scores.shape
    index, weight = t.new_empty((c, slots), dtype=torch.int32), t.new_empty((c, slots))
    gap, stats = torch.empty_like(scores), t.new_empty((c, 3))
    args = scores, t, start, index, weight, gap, stats, n, *views, slots, n // views.tokens * views.special
    load(scores.device).launch("draw", (c, 1, 1), (128, 1, 1), *args)
    return index, weight, gap, stats


def attend(  # noqa: PLR0913, PLR0917 - the queries by cluster, the lists of `draw` and the correction
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    order: torch.Tensor,
    first: torch.Tensor,
    size: torch.Tensor,
    largest: int,
    drawn: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    mass: torch.Tensor,
    shift: torch.Tensor,
) -> None:
    """Write `softmax(q k^T + weights) v` into the rows of `out` that the clusters' queries have, fp16 `[N, 64]`.

    Cluster `c` has the queries `order[first[c] ...]`, `size[c]` (at most `largest`) of them, all int32, and reads the
    keys `drawn` (indices, weights, statistics) with the corrections `mass` `[C]` and `shift` `[C, 64]` per drawn key
    that was not certain.
    """
    index, weight, stats = drawn
    tensors = q, k, v, out
    if any(t.dtype != torch.float16 or t.shape[-1] != 64 or t.stride(-1) != 1 or t.stride(0) % 8 for t in tensors):  # noqa: PLR2004
        msg = "key_sampling.attend: fp16 [N, 64] tokens with unit stride and rows of 16-byte steps"
        raise ValueError(msg)
    args = *tensors, order, first, size, index, weight, stats, mass, shift, *(t.stride(0) for t in tensors)
    load(q.device).launch("attend", (-(-largest // 64), len(index), 1), (128, 1, 1), *args, index.shape[1])
