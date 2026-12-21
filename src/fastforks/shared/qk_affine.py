"""Shared rotary transformer blocks and query/key normalization for multi-view models and optical flow."""

import functools
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from fastforks.shared.rope2d import add_swapped_, eager_rotation

Rotate = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@functools.cache
def _swap_index(device: torch.device) -> torch.Tensor:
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

    `sin` carries the rotation sign (VGGT / Pi3 / AnySplat / MegaFlow tables); `norm_rotate`'s two-step path.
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


def norm_rotate(  # noqa: PLR0913 - the q|k, its norm and RoPE operands, the fallback rotate
    qk: torch.Tensor,
    affine: tuple[torch.Tensor, torch.Tensor],
    tab: tuple[torch.Tensor, torch.Tensor],
    eps: float,
    rotate: Rotate,
    *,
    fused: bool = False,
) -> torch.Tensor:
    """The q/k LayerNorm + RoPE of raw `[B, N, 2, H, 64]` q|k: affine-free `group_norm` per row, then `rotate`.

    `fused` (kernels runners): `rope_affine.norm_apply` does both in one pass (fp32 statistics as `group_norm`);
    the two-step path when an operand is not supported or autograd records.
    """
    w, bb = affine
    if fused and not torch.is_grad_enabled():
        from fastforks.kernels import rope_affine  # noqa: PLC0415 - kernels runners only

        out = rope_affine.norm_apply(qk, w, bb, tab, eps)
        if out is not None:
            return out
    b, n, two, h, d = qk.shape
    nrm = F.group_norm(qk.reshape(b * n, two * h, d), two * h, None, None, eps).view(b, n, two, h, d)
    return rotate(nrm, w, bb, *tab)


def rotary_block(  # noqa: PLR0913 - runner-specific attention, affine cache and rotary implementation
    blk: Any,  # noqa: ANN401 - vendored VGGT and Pi3 blocks
    x: torch.Tensor,
    tab: tuple[torch.Tensor, torch.Tensor],
    *,
    attention: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor],
    affine: Callable[[Any], tuple[torch.Tensor, torch.Tensor]],
    rotate: Rotate = qk_rotate,
    fused: bool,
) -> torch.Tensor:
    """Apply rotary attention and the GELU MLP to frame or global tokens.

    Project Q and K together for contiguous normalization. Pi3's output heads omit Q/K normalization
    and LayerScale. The input may still be needed by another head, so only reuse private intermediates.
    """
    a = blk.attn
    b, n, c = x.shape
    heads, d = a.num_heads, c // a.num_heads
    xn = blk.norm1(x)
    qk = F.linear(xn, a.qkv.weight[: 2 * c], a.qkv.bias[: 2 * c]).view(b, n, 2, heads, d)
    v = F.linear(xn, a.qkv.weight[2 * c :], a.qkv.bias[2 * c :]).view(b, n, heads, d)
    del xn
    if isinstance(a.q_norm, torch.nn.Identity):
        cos, sin = tab
        qk = torch.addcmul(qk * cos, rope_swap(qk), sin)
    else:
        qk = norm_rotate(qk, affine(a), tab, a.q_norm.eps, rotate, fused=fused)
    o = attention(qk[:, :, 0], qk[:, :, 1], v, a.scale)
    del qk, v
    o = F.linear(o, a.proj.weight, a.proj.bias)
    x = torch.addcmul(x, o, blk.ls1.gamma) if hasattr(blk.ls1, "gamma") else x + o
    del o
    m = blk.mlp
    hidden = F.linear(blk.norm2(x), m.fc1.weight, m.fc1.bias)
    hidden = torch.ops.aten.gelu_(hidden) if eager_rotation(hidden) else F.gelu(hidden)
    out = F.linear(hidden, m.fc2.weight, m.fc2.bias)
    if hasattr(blk.ls2, "gamma"):
        return torch.addcmul(x, out, blk.ls2.gamma) if torch.is_grad_enabled() else x.addcmul_(out, blk.ls2.gamma)
    return x + out if torch.is_grad_enabled() else x.add_(out)
