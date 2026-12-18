"""Attention for fixed-size ONNX graphs that materialize the full score matrix."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def export_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    score_bytes: int = 384 << 20,
) -> torch.Tensor:
    """Split non-causal BHND attention over queries only, retaining the complete softmax for each row."""
    batch, heads, length, _ = query.shape
    rows = max(1, score_bytes // (batch * heads * key.shape[-2] * query.element_size()))
    if length <= rows:
        return F.scaled_dot_product_attention(query, key, value, scale=scale)
    return torch.cat(
        [F.scaled_dot_product_attention(q, key, value, scale=scale) for q in query.split(rows, dim=2)], dim=2
    )
