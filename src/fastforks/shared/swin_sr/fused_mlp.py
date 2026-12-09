"""A Swin block's MLP half as one in-place kernel (`fastforks.kernels.swin_mlp`), for the kernels runners.

`attach(block)` pads the block's `mlp` (fc1, GELU, fc2) and `norm2` for the kernel once, where it has one: fp16 CUDA
weights, exact (erf) GELU, C in `swin_mlp.WIDTHS`; `attached(block)` says whether it did. `residual_mlp_(block, x)`
adds the MLP half to the tokens `x` in place: pre-norm `x + mlp(norm2(x))` (SwinIR, HAT's HAB and OCAB, DRCT),
post-norm `x + norm2(mlp(x))` (Swin2SR, `post=True`). Blocks without a kernel and strided tokens take the module calls.
One pass over the tokens instead of five (LayerNorm, fc1, GELU, fc2, residual) and no [tokens, 2C] hidden tensor:
SwinIR-M at 520 x 520, 4.5 -> 2.25 ms and 465 -> 93 MB per block (results/kopt_2026-12-09). Inference only: drop paths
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
        and swin_mlp.supported(fc1.in_features, post=post)
    ):
        return False
    swin_mlp.load(fc1.weight.device)
    setattr(block, _ATTR, swin_mlp.prepare(fc1, fc2, norm, post=post))
    return True


def attached(block: nn.Module) -> bool:
    """Whether `attach` prepared the kernel for `block`."""
    return hasattr(block, _ATTR)


def residual_mlp_(block: nn.Module, x: torch.Tensor, *, post: bool = False) -> torch.Tensor:
    """`x` plus the block's MLP half, in place (`post` as in `attach`); returns `x`."""
    p: swin_mlp.Prepared | None = getattr(block, _ATTR, None)
    if p is not None and x.is_contiguous() and x.dtype == torch.float16 and x.data_ptr() % 8 == 0:
        return swin_mlp.mlp_(x, p)
    if post:
        return x.add_(block.norm2(block.mlp(x)))  # ty: ignore[call-non-callable]
    return x.add_(block.mlp(block.norm2(x)))  # ty: ignore[call-non-callable]
