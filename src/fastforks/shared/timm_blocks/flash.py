"""timm `Attention` through the `fastbb` flash kernel (the kernels paths of WAFT and WAFT-Stereo).

With a `dpt_fused` library (`use_flash_attention(model, fused=...)`) the whole pre-norm `Block` runs on its fp16
GEMMs: qkv + bias, proj + bias + residual, fc1 + bias + GELU, fc2 + bias + residual (in place on the block's own
intermediate), each one kernel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import nn

from fastforks._core.patch import override
from fastforks.kernels.fastbb import Flash64

from .net.vit import Attention, Block

if TYPE_CHECKING:
    from fastforks.kernels.dpt_fused import DptFused


def _attention_forward(self: Attention, x: torch.Tensor) -> torch.Tensor:
    """A timm `Attention` at eval (no q / k norm) with the `fastbb` flash kernel; the same math as SDPA."""
    b, n, c = x.shape
    flash: Flash64 = self.flash  # ty: ignore[invalid-assignment]  # set by `use_flash_attention`
    d = c // self.num_heads
    q, k, v = self.qkv(x).view(b, n, 3, self.num_heads, d).unbind(2)
    return self.proj(flash(q, k, v, d**-0.5).view(b, n, c))  # [B, N, H, 64] views, head dim checked at setup


def _block_forward(self: Block, x: torch.Tensor) -> torch.Tensor:
    """A timm `Block` at eval (no layer scale / drop path) on `dpt_fused` GEMMs with the epilogues fused.

    The input is not written (callers keep intermediate tokens); the second residual adds in place into the block's
    own first-residual output.
    """
    k: DptFused = self.fused  # ty: ignore[invalid-assignment]  # set by `use_flash_attention`
    a, m = self.attn, self.mlp
    b, n, c = x.shape
    d = c // a.num_heads
    q, kk, v = k.gemm(self.norm1(x), a.qkv.weight, a.qkv.bias).view(b, n, 3, a.num_heads, d).unbind(2)
    flash = cast("Flash64", a.flash)  # set by `use_flash_attention`
    x = k.gemm(flash(q, kk, v, d**-0.5).view(b, n, c), a.proj.weight, a.proj.bias, res=x.contiguous())
    hid = k.gemm(self.norm2(x), m.fc1.weight, m.fc1.bias, act=k.gelu)
    return k.gemm(hid, m.fc2.weight, m.fc2.bias, res=x, out=x)


def use_flash_attention(model: nn.Module, variant: str = "hh", fused: DptFused | None = None) -> int:
    """Route every timm `Attention` in `model` (fp16, eval, head dim 64) through one `Flash64(variant)`.

    q, k and v are read as views of the packed qkv (SDPA's input needs a permute and its output a transpose copy).
    The `Flash64` probes its first launches and widens its accumulation if one overflows (see `fastbb.Flash64`).
    `fused`: every timm `Block` (Linear MLP, no layer scale) also runs its GEMMs on this `dpt_fused` library (fp16
    accumulation, bias / GELU / residual in the epilogues). Returns the number of attention modules changed.

    Raises:
        TypeError: An attention has q / k norms.
        ValueError: An attention's head dim is not 64.
    """
    flash, n = Flash64(variant), 0
    for m in model.modules():
        if isinstance(m, Attention):
            if not (isinstance(m.q_norm, nn.Identity) and isinstance(m.k_norm, nn.Identity)):
                msg = "use_flash_attention: q / k norms are not implemented"
                raise TypeError(msg)
            if m.qkv.in_features != 64 * m.num_heads:
                msg = f"use_flash_attention: head dim {m.qkv.in_features // m.num_heads}, expected 64"
                raise ValueError(msg)
            m.flash = flash  # ty: ignore[invalid-assignment]  # a plain attribute, not a submodule
            override(m, _attention_forward)
            n += 1
        elif fused is not None and isinstance(m, Block) and isinstance(m.mlp.fc1, nn.Linear):
            m.fused = fused  # ty: ignore[invalid-assignment]  # a plain attribute, not a submodule
            override(m, _block_forward)
    return n
