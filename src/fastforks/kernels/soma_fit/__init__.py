"""SOMA identity fit for gem-x-body (`fit.cu`): every inner joint's best-fit rotation in float64.

`first`: the covariance gather and the rotation of `cuda.GpuFitter.rotations`' first fit in two launches (no
`[rows, N, 3, 3]` product). `rotation`: `cuda._best_rotation` for small `[rows, N, 3]` pairs. Not bit-equal to the
torch path: another summation order and an own 3x3 SVD (one-sided Jacobi), ~1e-15 apart.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks._core.kernels import cubin_library, linear

# p: pointer, i: int32 (must match the extern "C" kernels in fit.cu)
SIGNATURES = {"cov": "pppppppiii", "kabsch": "pppppiiiiiii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def first(
    mesh: torch.Tensor, centre: torch.Tensor, near: torch.Tensor, origin: torch.Tensor, count: torch.Tensor
) -> torch.Tensor | None:
    """Rotations `[B, M, 3, 3]` float64 fitting `mesh[b, near[m]] - centre[b, m]` to `origin[m]`; None if unavailable.

    `mesh` `[B, V, 3]` and `centre` `[B, M, 3]` float32; `near` `[M, N]` int64 (the first `count[m]` real), `origin`
    `[M, N, 3]` float64 (0 past the count).
    """
    try:
        lib = load(mesh.device)
    except KernelUnavailableError:
        return None
    batch, verts = mesh.shape[:2]
    joints, width = near.shape
    rows = batch * joints
    h = mesh.new_empty((rows, 9), dtype=torch.float64)
    t01 = mesh.new_empty((rows, 6), dtype=torch.float64)
    out = mesh.new_empty((batch, joints, 3, 3), dtype=torch.float64)
    if rows:
        lib.launch(
            "cov", (joints, batch, 1), (256, 1, 1), h, t01, mesh.contiguous(), centre.contiguous(), near, origin, count,
            verts, joints, width,
        )  # fmt: skip
        lib.launch(
            "kabsch", *linear(rows, 128), out, h, t01, origin, count, 6, width * 3, joints, joints, 2,
            int(width > 1), rows,
        )  # fmt: skip
    return out


def rotation(target: torch.Tensor, origin: torch.Tensor, count: torch.Tensor) -> torch.Tensor | None:
    """`cuda._best_rotation` for float64 pairs `[R, N, 3]` (0 past the count); `count` `[P]` int64, per row r % P."""
    try:
        lib = load(target.device)
    except KernelUnavailableError:
        return None
    rows, width = target.shape[:2]
    out = target.new_empty((rows, 3, 3))
    if rows:
        lib.launch(
            "kabsch", *linear(rows, 128), out, None, target.contiguous(), origin.contiguous(), count, width * 3,
            width * 3, rows, len(count), width, int(width > 1), rows,
        )  # fmt: skip
    return out
