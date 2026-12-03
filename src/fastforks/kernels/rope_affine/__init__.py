"""Rotary embedding of group-normalised q / k with the norm's affine folded in (one pass instead of four)."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"rope_affine": "ppppppli", "norm_rope_affine": "pppppplif", "norm_rope_half": "pppppplif"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
HEAD_DIM = 64


def _launch(
    name: str, x: torch.Tensor, w: torch.Tensor, bb: torch.Tensor, tab: tuple[torch.Tensor, torch.Tensor], *extra: float
) -> torch.Tensor | None:
    """Check the operands (see `apply`) and launch one thread per 8 elements; None when one is not supported."""
    cos, sin = tab
    b, n, two, heads, d = x.shape
    ok = (
        x.is_cuda
        and two == 2  # noqa: PLR2004
        and d == HEAD_DIM
        and all(t.dtype == torch.float16 and t.device == x.device and t.is_contiguous() for t in (x, w, bb, cos, sin))
        and w.numel() == bb.numel() == 2 * d
        and cos.shape == sin.shape == (b, n, 1, 1, d)
        and all(t.data_ptr() % 16 == 0 for t in (x, w, bb, cos, sin))
    )
    if not ok:
        return None
    out = torch.empty_like(x)
    vecs = x.numel() // 8
    if vecs:
        load(x.device).launch(
            name, ((vecs + 255) // 256, 1, 1), (256, 1, 1), x, w, bb, cos, sin, out, vecs, heads, *extra
        )
    return out


def apply(
    nrm: torch.Tensor, w: torch.Tensor, bb: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor | None:
    """`[B, N, 2, H, 64]` fp16 -> the rotated q|k, or None when an operand is not supported.

    `w`, `bb`: `[2, 1, 64]` norm weight and bias; `cos`, `sin`: `[B, N, 1, 1, 64]`.
    """
    return _launch("rope_affine", nrm, w, bb, (cos, sin))


def norm_apply(  # noqa: PLR0913 - the q|k, its affine, the tables, eps and the swap mode
    qk: torch.Tensor,
    w: torch.Tensor,
    bb: torch.Tensor,
    tab: tuple[torch.Tensor, torch.Tensor],
    eps: float,
    *,
    half_swap: bool = False,
) -> torch.Tensor | None:
    """`apply` on the raw q|k: the group_norm (one group per 64-row, no affine, fp32 statistics) in the same pass.

    `tab`: the `(cos, sin)` tables. `half_swap`: instead `addcmul(y * cos, y.roll(32, -1), sin)` of
    `y = addcmul(bb, group_norm(qk), w)`, rounded as those torch ops (LingBot-Map global blocks).
    """
    return _launch("norm_rope_half" if half_swap else "norm_rope_affine", qk, w, bb, tab, float(eps))
