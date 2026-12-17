"""The 2D RoPE of VGGT and Depth Anything 3 (same upstream module) with a table sized by the token count."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.mlx_cast import to_run_dtype
from fastforks._core.tracing import in_onnx_export


def rope_forward(self: nn.Module, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Upstream `RotaryPositionEmbedding2D.forward` with a table sized by the token count, not `positions.max()`.

    Positions are at most the token count, and a longer table has the same rows, so the result is unchanged; the
    data-dependent size made torch.export fail and cost a device sync. Both halves rotate in one pass:
    `tokens cos + swap(tokens) sin` with the y | x tables side by side, `swap` exchanging the quarters of each half
    (the sign of upstream's `(-x2, x1)` sits in the sin table). Use with `override(rope, rope_forward)`.
    """
    rope: Any = self
    d = tokens.size(-1) // 2
    cc, sc = rope._compute_frequency_components(d, tokens.size(-2) + 1, tokens.device, tokens.dtype)  # noqa: SLF001
    if eager_rotation(tokens) and cc.dtype == tokens.dtype == sc.dtype:
        # Gather both coordinates in one operation per table. Keep each product
        # and the final addcmul in the same precision as the unsplit expression.
        x = tokens.unflatten(-1, (2, d))
        out = x * F.embedding(positions, cc)[:, None]
        add_swapped_(out, x, F.embedding(positions, sc)[:, None], first_sign=-1)
        return out.flatten(-2)
    sc = torch.cat((-sc[:, : d // 2], sc[:, d // 2 :]), -1)
    cos, sin = (torch.cat((F.embedding(positions[..., 0], t), F.embedding(positions[..., 1], t)), -1) for t in (cc, sc))
    swapped = tokens.unflatten(-1, (2, 2, d // 2)).flip(-2).flatten(-3)
    out = torch.addcmul(tokens * cos[:, None], swapped, sin[:, None])
    return to_run_dtype(out, tokens.dtype)  # the MLX twin's float32 tables would lift a float16 attention to float32


def eager_rotation(x: torch.Tensor) -> bool:
    """Use short-lived writable projections only for eager CUDA inference."""
    return (
        not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and not in_onnx_export()
        and not torch.is_grad_enabled()
        and x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
    )


def rotate_halves_(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> None:
    """Rotate a disposable projection, preserving separate product rounding and the table's two halves.

    The caller selects the spatial rows of a fresh tensor. Prefix tokens need no concatenation. Broadcasting
    also supports an extra grid axis when each coordinate rotates its own part of the head.
    """
    left, right = x.chunk(2, dim=-1)
    first, second = sin.chunk(2, dim=-1)
    # Save both cross terms before writing into the original storage.
    from_left, from_right = left * second, right * first
    x.mul_(cos)
    left.sub_(from_right)
    right.add_(from_left)


def add_swapped_(out: torch.Tensor, x: torch.Tensor, scale: torch.Tensor, *, first_sign: int = 1) -> None:
    """Add the exchanged halves times scale without materializing a swapped projection.

    Caller supplies independent output storage and separates the two coordinate axes.
    Signed tables already contain the negation on the first half.
    """
    left, right = out.chunk(2, dim=-1)
    first, second = x.chunk(2, dim=-1)
    a, b = scale.chunk(2, dim=-1)
    left.addcmul_(second, a, value=first_sign)
    right.addcmul_(first, b)
