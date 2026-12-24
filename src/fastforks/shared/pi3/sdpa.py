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
    if q.dtype != torch.bfloat16 or attn_mask is not None:
        backends = [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]
    elif torch.backends.cuda.is_flash_attention_available():
        backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]  # Turing cards have no flash
    else:  # Windows wheels have no flash: a FLASH-only list raised "No available kernel" there
        backends = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH, SDPBackend.CUDNN_ATTENTION]
    with sdpa_kernel(backends):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
