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


class RotateQK:
    """Quarter-swap 2D RoPE after separate query and key normalization, preserving the fp16 rounding."""

    def __init__(self, device: torch.device) -> None:
        """Allocate the identity affine once to keep the separate mul and addcmul roundings."""
        self.weight = torch.ones(2, 1, HEAD_DIM, dtype=torch.float16, device=device)
        self.bias = torch.zeros_like(self.weight)

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate [B, N, heads, 64] using shared [N, 1, 64] cosine and signed sine tables.

        Raises:
            ValueError: The operands do not meet the kernel's layout or precision requirements.
        """
        b, n, _, d = q.shape

        def table(t: torch.Tensor) -> torch.Tensor:
            return t.view(1, n, 1, 1, d).expand(b, -1, -1, -1, -1).contiguous()

        out = apply(torch.stack((q, k), 2), self.weight, self.bias, table(cos), table(sin))
        if out is None:
            msg = "Expected CUDA fp16 queries, keys and rotary tables with head width 64"
            raise ValueError(msg)
        query, key = out.unbind(2)
        return query, key
