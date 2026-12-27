from math import pi

import torch
from torch import Tensor

RAD2DEG = 180 / pi


def solve_small_export(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Solve tiny normal equations with partial pivoting using ONNX-supported operations."""
    n = a.shape[-1]
    rows = [torch.cat((a[..., i, :], b[..., i, None]), dim=-1) for i in range(n)]
    singular = torch.zeros_like(b[..., 0], dtype=torch.bool)
    for k in range(n):
        candidates = torch.stack([rows[j][..., k].abs() for j in range(k, n)], dim=-1)
        pivot_index = candidates.argmax(dim=-1) + k
        pivot_row = sum(
            torch.where((pivot_index == j)[..., None], rows[j], torch.zeros_like(rows[j])) for j in range(k, n)
        )
        old_row = rows[k]
        rows = [torch.where((pivot_index == j)[..., None], old_row, rows[j]) if j > k else rows[j] for j in range(n)]
        rows[k] = pivot_row
        pivot = pivot_row[..., k]
        singular = singular | (pivot == 0)
        safe = torch.where(pivot == 0, torch.ones_like(pivot), pivot)
        rows[k] = rows[k] / safe[..., None]
        rows = [rows[j] - rows[j][..., k, None] * rows[k] if j != k else rows[k] for j in range(n)]
    return torch.stack([row[..., -1] for row in rows], dim=-1), singular.to(torch.int32)


def fast_small_matmul(a: Tensor, b: Tensor) -> Tensor:
    """Fast batched matrix multiplication for small matrices (size < 8x8).

    Code from Georg Bökman and Horace He:
    https://discuss.pytorch.org/t/multiplying-large-batches-of-small-matrices-fast/201181/2

    Args:
        a: (..., N, M) tensor.
        b: (..., M, P) tensor.

    Returns:
        (..., N, P) matmul result.
    """
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(dim=-2)


def solve_2dweighted_lstsq(
    As: Tensor, bs: Tensor, Ws: Tensor | None = None, mask: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Solve linear least-squares by forming the normal equations + LU decomposition.

    This function solves the (possibly weighted or/and masked) linear system of equations
    by forming the normal equations an using LU decomposition. As such, this function is
    fast, at the expense of reduced numerical stability that may be significant for
    ill-conditioned systems.

    Args:
        As: (..., N, 2, D) stacked design matrices.
        bs: (..., N, 2) observations.
        Ws: (..., N, 2, 2) matrix weights for each 2D error.
        mask: (..., N) boolean mask for valid observations.

    Returns:
        (..., D) least-squares solution.
        (...,) integer tensor indicating success. 0 if successful. Otherwise, an
            illegal value was found (<0) or the system is singular (>0).
    """
    WAs = As if Ws is None else fast_small_matmul(Ws, As)
    WAs = WAs if mask is None else WAs * mask[..., None, None]
    # fastforks: sums of the per-observation products in one reduction each (a GEMM over every pixel is split-K cuBLAS)
    AtWA = (WAs[..., None] * As[..., None, :]).sum((-4, -3))  # (..., D, D)
    AtWb = (WAs * bs[..., None]).sum((-3, -2))[..., None]  # (..., D, 1)
    # fastforks: the elementwise solve on CUDA too (no cuSOLVER: missing on JetPack 6)
    sol, info = (solve_small_export if torch.compiler.is_exporting() or AtWA.is_cuda else torch.linalg.solve_ex)(AtWA, AtWb.squeeze(-1))
    sol = sol.nan_to_num(1, 1, 1)
    return sol, info
