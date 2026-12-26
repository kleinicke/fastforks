"""A Swin block's MLP half as one in-place kernel (`fastforks.kernels.swin_mlp`), for the kernels runners.

`attach(block)` pads the block's `mlp` (fc1, GELU, fc2) and `norm2` for the kernel once, where it has one: fp16 CUDA
weights, exact (erf) GELU, C in `swin_mlp.WIDTHS`; `attached(block)` says whether it did. `residual_mlp_(block, x)`
adds the MLP half to the tokens `x` in place: pre-norm `x + mlp(norm2(x))` (SwinIR, HAT's HAB and OCAB, DRCT),
post-norm `x + norm2(mlp(x))` (Swin2SR, `post=True`). Blocks without a kernel and strided tokens take the module calls.
One pass over the tokens instead of five (LayerNorm, fc1, GELU, fc2, residual) and no [tokens, 2C] hidden tensor:
SwinIR-M at 520 x 520, 4.5 -> 2.25 ms and 465 -> 93 MB per block. Inference only: drop paths
and dropouts are identities (the module-call fallback skips `drop_path`, which OCAB lacks).
"""

from __future__ import annotations

import torch
from torch import nn

from fastforks.kernels import swin_mlp

_ATTR = "_fused_mlp"


def attach(block: nn.Module, *, post: bool = False) -> bool:
    """Prepare `block.mlp` + `block.norm2` for the kernel; False (nothing attached) where none covers them."""
    mlp, norm = getattr(block, "mlp", None), getattr(block, "norm2", None)
    fc1, fc2, act = (getattr(mlp, name, None) for name in ("fc1", "fc2", "act"))
    if not (
        isinstance(norm, nn.LayerNorm)
        and isinstance(fc1, nn.Linear)
        and isinstance(fc2, nn.Linear)
        and isinstance(act, nn.GELU)
        and act.approximate == "none"
        and fc1.weight.is_cuda
        and fc1.weight.dtype == torch.float16
        and fc2.out_features == fc1.in_features
        and swin_mlp.supported(fc1.in_features, fc1.weight.device, post=post)
    ):
        return False
    swin_mlp.load(fc1.weight.device)
    p = swin_mlp.prepare(fc1, fc2, norm, post=post)
    fc1.weight.data = p.w1[: fc1.out_features, : fc1.in_features]  # one copy for the kernel and the module call
    setattr(block, _ATTR, p)
    return True


def attached(block: nn.Module) -> bool:
    """Whether `attach` prepared the kernel for `block`."""
    return hasattr(block, _ATTR)


def residual_mlp_(  # noqa: PLR0913 - the block, its tokens and the optional folded residual terms
    block: nn.Module,
    x: torch.Tensor,
    *,
    post: bool = False,
    add: torch.Tensor | None = None,
    add2: torch.Tensor | None = None,
    scale2: float = 1.0,
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """`x` plus the block's MLP half, in place (`post` as in `attach`); returns `x`.

    `add` (`add2`: only with it): the residual is `x + add + scale2 * add2` (the attention half's projection, HAT's
    convolution), summed by the kernel as it loads its rows instead of by separate add kernels; the result goes into
    `add` (returned) and `x` (the block input, which the residual group adds again) is only read. `gate` (`[B, C]`):
    `add2` times it per batch and channel first (HAT's channel attention).
    """
    p: swin_mlp.Prepared | None = getattr(block, _ATTR, None)
    if (add2 is not None and add is None) or (gate is not None and add2 is None):
        msg = "`add2` needs `add`, `gate` needs `add2`"
        raise ValueError(msg)
    fused = (
        p is not None
        and _fits(x)
        and (add is None or _fits(add))
        and (add2 is None or _fits_rows(add2))
        and (gate is None or (_fits(gate) and gate.dim() == 2 and x.dim() >= 3 and gate.shape[0] == x.shape[0]))  # noqa: PLR2004 - [B, C] / [B, ..., C]
    )
    if add is not None and not fused:  # the unfused adds, in the kernel's order
        if gate is not None and add2 is not None:
            add2 = add2 * gate.view(gate.shape[0], *(1,) * (add2.dim() - 2), -1)
        x = add.add_(x) if add2 is None else add.add_(x).add_(add2, alpha=scale2)
        add = add2 = gate = None
    if p is not None and _fits(x):
        return swin_mlp.mlp_(x, p, add=add, add2=add2, scale2=scale2, gate=gate)
    if post:
        return x.add_(block.norm2(block.mlp(x)))  # ty: ignore[call-non-callable]
    return x.add_(block.mlp(block.norm2(x)))  # ty: ignore[call-non-callable]


def _fits(t: torch.Tensor) -> bool:
    return t.is_contiguous() and t.dtype == torch.float16 and t.data_ptr() % 8 == 0


def _fits_rows(t: torch.Tensor) -> bool:  # e.g. HAT-x4's convolution: 180 of 184 channels
    lda = swin_mlp.row_stride(t)
    return lda is not None and lda % 4 == 0 and t.dtype == torch.float16 and t.data_ptr() % 8 == 0
