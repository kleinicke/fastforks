"""Multi-head attention shared by the DETR-style detection families."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Attention(nn.Module):
    """`nn.MultiheadAttention` (batch first, no masks) with its parameter names, as scaled-dot-product attention."""

    linear = staticmethod(F.linear)  # kernels mode: `conv_ops.linear` (`conv_ops.fuse_linears`)

    def __init__(self, d: int, heads: int) -> None:
        """Create the parameters."""
        super().__init__()
        self.heads = heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d, d))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * d))
        self.out_proj = nn.Linear(d, d)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """`[B, S, d]` queries, keys, values -> `[B, Sq, d]`."""
        d = q.shape[-1]
        w, b = self.in_proj_weight, self.in_proj_bias
        q, k, v = (self.linear(t, w[i * d : (i + 1) * d], b[i * d : (i + 1) * d]) for i, t in enumerate((q, k, v)))
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.transpose(1, 2).flatten(2))
