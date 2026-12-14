"""Attention dispatch shared by the Pi3 encoders and geometry decoders."""

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Let PyTorch tile CPU attention and preserve Pi3's CUDA backend selection."""
    if q.device.type == "cpu":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
    backends = (
        [SDPBackend.FLASH_ATTENTION]
        if q.dtype == torch.bfloat16 and attn_mask is None
        else [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]
    )
    with sdpa_kernel(backends):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
