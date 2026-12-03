"""Stack query and key normalization parameters for fused rotary attention."""

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

Rotate = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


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
