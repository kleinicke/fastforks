"""Rotary embedding of group-normalised q / k with the norm's affine folded in (one pass instead of four)."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"rope_affine": "ppppppli"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
HEAD_DIM = 64


def apply(
    nrm: torch.Tensor, w: torch.Tensor, bb: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor | None:
    """`[B, N, 2, H, 64]` fp16 -> the rotated q|k, or None when an operand is not supported.

    `w`, `bb`: `[2, 1, 64]` norm weight and bias; `cos`, `sin`: `[B, N, 1, 1, 64]`.
    """
    b, n, two, heads, d = nrm.shape
    ok = (
        nrm.is_cuda
        and two == 2  # noqa: PLR2004
        and d == HEAD_DIM
        and all(
            t.dtype == torch.float16 and t.device == nrm.device and t.is_contiguous() for t in (nrm, w, bb, cos, sin)
        )
        and w.numel() == bb.numel() == 2 * d
        and cos.shape == sin.shape == (b, n, 1, 1, d)
        and all(t.data_ptr() % 16 == 0 for t in (nrm, w, bb, cos, sin))
    )
    if not ok:
        return None
    out = torch.empty_like(nrm)
    vecs = nrm.numel() // 8
    if vecs:
        load(nrm.device).launch(
            "rope_affine", ((vecs + 255) // 256, 1, 1), (256, 1, 1), nrm, w, bb, cos, sin, out, vecs, heads
        )
    return out
