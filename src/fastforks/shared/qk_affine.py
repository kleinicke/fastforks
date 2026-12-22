"""Shared rotary transformer blocks and query/key normalization for multi-view models and optical flow."""

import functools
import weakref
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from fastforks.shared.rope2d import add_swapped_, eager_rotation


@functools.cache
def _swap_index(device: torch.device) -> torch.Tensor:
    with torch.inference_mode(False):  # a cached tensor also serves autograd; positional for dynamo
        return torch.tensor([*range(16, 32), *range(16), *range(48, 64), *range(32, 48)], device=device)


def rope_swap(t: torch.Tensor) -> torch.Tensor:
    """Swap the two 16-wide quarters inside each 32-wide RoPE half of the last (64) dim (y half, x half).

    An `index_select`, not `flip`: MPS's flip of the `[..., 2, 2, 16]` view is ~70x slower (torch 2.14).
    """
    index = _swap_index.__wrapped__(t.device) if torch.compiler.is_compiling() else _swap_index(t.device)
    return t.index_select(-1, index)


def qk_rotate(
    nrm: torch.Tensor, w: torch.Tensor, bb: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, /
) -> torch.Tensor:
    """The q/k LayerNorm affine + 2D RoPE on the normalised q|k: `nrm*(w*cos) + swap(nrm)*(swap(w)*sin) + bb-terms`.

    `sin` carries the rotation sign (VGGT / Pi3 / AnySplat / MegaFlow tables).
    """
    y = torch.addcmul(bb * cos, rope_swap(bb), sin)
    out = torch.addcmul(y, nrm, w * cos)
    if eager_rotation(nrm):
        scale = rope_swap(w) * sin
        add_swapped_(out.unflatten(-1, (2, 32)), nrm.unflatten(-1, (2, 32)), scale.unflatten(-1, (2, 32)))
        return out
    return out.addcmul_(rope_swap(nrm), rope_swap(w) * sin)


def cached_qk_affine(
    attention: Any,  # noqa: ANN401 - vendored attention modules
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return stacked Q/K weights and biases, each `[2, 1, head_dim]`."""
    # Graph capture can wrap modules in temporary objects whose IDs may be reused by other blocks.
    key = None if torch.compiler.is_compiling() else id(attention)
    if key is not None and key in cache:
        return cache[key]
    affine = (
        torch.stack([attention.q_norm.weight, attention.k_norm.weight])[:, None],
        torch.stack([attention.q_norm.bias, attention.k_norm.bias])[:, None],
    )
    if key is not None:
        cache[key] = affine
    return affine


class FusedRotary:
    """The kernels runners' parts of `rotary_block`: `dpt_fused` GEMMs (fp16 accumulation) and `rope_affine`.

    fc1 + GELU and both `LayerScale * (out + bias) + residual` finish in the GEMMs' registers (LayerScale in fp32, one
    rounding instead of the two of `addcmul`). Not differentiable: `rotary_block` takes the PyTorch path under autograd.
    """

    def __init__(self, device: torch.device) -> None:
        """Load the libraries for `device`."""
        from fastforks.kernels import dpt_fused, rope_affine  # noqa: PLC0415 - kernels runners only

        rope_affine.load(device)
        self._rope = rope_affine
        self.dpt = dpt_fused.load(device)
        self.linear = self.dpt.gemm
        self._scales: weakref.WeakKeyDictionary[torch.nn.Module, torch.Tensor] = weakref.WeakKeyDictionary()
        self._no_norm = tuple(torch.full((2, 1, 64), i, dtype=torch.float16, device=device) for i in (1.0, 0.0))

    def rotate(
        self,
        qk: torch.Tensor,
        affine: tuple[torch.Tensor, torch.Tensor] | None,
        tab: tuple[torch.Tensor, torch.Tensor],
        eps: float,
    ) -> torch.Tensor:
        """The q/k LayerNorm (`affine`; None: no norm) + RoPE in one pass, rounded as the PyTorch ops.

        Raises:
            ValueError: An operand the kernels do not support.
        """
        if affine is None:
            out = self._rope.apply(qk, *self._no_norm, *tab)
        else:
            out = self._rope.norm_apply(qk, *affine, tab, eps)
        if out is None:
            msg = f"expected contiguous CUDA fp16 [B, N, 2, H, 64] q|k and matching tables, got {tuple(qk.shape)}"
            raise ValueError(msg)
        return out

    def _scale(self, ls: Any) -> torch.Tensor | None:  # noqa: ANN401 - vendored LayerScale / Identity
        """The LayerScale `gamma` in fp32, cached per module; None without LayerScale."""
        if not hasattr(ls, "gamma"):
            return None
        s = self._scales.get(ls)
        if s is None:
            s = self._scales[ls] = ls.gamma.detach().float().contiguous()
        return s

    def residuals(self, blk: Any, x: torch.Tensor, o: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - vendored Block
        """The block after its attention `o`: `x + ls1 * proj(o)`, then `+ ls2 * mlp(norm2(.))`. Only reads `x`."""
        a, m = blk.attn, blk.mlp
        x = self.linear(o, a.proj.weight, a.proj.bias, scale=self._scale(blk.ls1), res=x)
        del o
        hidden = self.linear(blk.norm2(x), m.fc1.weight, m.fc1.bias, act=self.dpt.gelu)
        return self.linear(hidden, m.fc2.weight, m.fc2.bias, scale=self._scale(blk.ls2), res=x, out=x)


def _rotary_attention(  # noqa: PLR0913 - see `rotary_block`
    a: Any,  # noqa: ANN401 - vendored attention
    xn: torch.Tensor,
    tab: tuple[torch.Tensor, torch.Tensor],
    *,
    attention: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor],
    affine: Callable[[Any], tuple[torch.Tensor, torch.Tensor]],
    fused: FusedRotary | None,
) -> torch.Tensor:
    """The attention output before its projection. Q and K are projected together: contiguous for their norm."""
    b, n, c = xn.shape
    heads, d = a.num_heads, c // a.num_heads
    linear = F.linear if fused is None else fused.linear
    qk = linear(xn, a.qkv.weight[: 2 * c], a.qkv.bias[: 2 * c]).view(b, n, 2, heads, d)
    v = linear(xn, a.qkv.weight[2 * c :], a.qkv.bias[2 * c :]).view(b, n, heads, d)
    del xn
    norm = not isinstance(a.q_norm, torch.nn.Identity)
    if fused is not None:
        qk = fused.rotate(qk, affine(a) if norm else None, tab, a.q_norm.eps if norm else 0.0)
    elif norm:
        nrm = F.group_norm(qk.reshape(b * n, 2 * heads, d), 2 * heads, None, None, a.q_norm.eps).view(qk.shape)
        qk = qk_rotate(nrm, *affine(a), *tab)
    else:
        cos, sin = tab
        qk = torch.addcmul(qk * cos, rope_swap(qk), sin)
    return attention(qk[:, :, 0], qk[:, :, 1], v, a.scale)


def rotary_block(  # noqa: PLR0913 - runner-specific attention, affine cache and kernels
    blk: Any,  # noqa: ANN401 - vendored VGGT and Pi3 blocks
    x: torch.Tensor,
    tab: tuple[torch.Tensor, torch.Tensor],
    *,
    attention: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor],
    affine: Callable[[Any], tuple[torch.Tensor, torch.Tensor]],
    fused: FusedRotary | None,
) -> torch.Tensor:
    """Apply rotary attention and the GELU MLP to frame or global tokens.

    Pi3's output heads omit Q/K normalization and LayerScale. The input may still be needed by another head, so only
    reuse private intermediates. `fused`: the kernels runners' passes (unused under autograd).
    """
    if torch.is_grad_enabled():
        fused = None
    attend = functools.partial(_rotary_attention, blk.attn, tab=tab, attention=attention, affine=affine, fused=fused)
    if fused is not None:
        return fused.residuals(blk, x, attend(blk.norm1(x)))
    a, m = blk.attn, blk.mlp
    o = F.linear(attend(blk.norm1(x)), a.proj.weight, a.proj.bias)
    x = torch.addcmul(x, o, blk.ls1.gamma) if hasattr(blk.ls1, "gamma") else x + o
    del o
    hidden = F.linear(blk.norm2(x), m.fc1.weight, m.fc1.bias)
    hidden = torch.ops.aten.gelu_(hidden) if eager_rotation(hidden) else F.gelu(hidden)
    out = F.linear(hidden, m.fc2.weight, m.fc2.bias)
    if hasattr(blk.ls2, "gamma"):
        return torch.addcmul(x, out, blk.ls2.gamma) if torch.is_grad_enabled() else x.addcmul_(out, blk.ls2.gamma)
    return x + out if torch.is_grad_enabled() else x.add_(out)
