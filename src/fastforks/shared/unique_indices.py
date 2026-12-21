"""Lexicographically ordered integer groups for scene geometry and image retrieval."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks._core.lazy import lazy
from fastforks._core.tracing import in_onnx_export

if TYPE_CHECKING:
    import torch
else:
    torch = lazy("torch")


def _eager(x: torch.Tensor) -> bool:
    return (
        x.device.type in {"cpu", "cuda"}
        and not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and not in_onnx_export()
    )


def _fits(x: torch.Tensor, start: int, stop: int) -> bool:
    """Check before packing. The following unique already has a data-dependent output size."""
    if not _eager(x) or not x.numel():
        return False
    low, high = torch.aminmax(x)
    return int(low) >= start and int(high) < stop


def unique_edges(a: torch.Tensor, b: torch.Tensor, *, vertex_count: int | None = None) -> torch.Tensor:
    """Sorted distinct undirected edges of two same-shaped integer index arrays.

    Supply vertex_count only for indices known to be in [0, vertex_count), e.g. from topk.
    The general path checks the index range before packing and preserves the order of large or signed IDs.
    """
    left, right = torch.minimum(a, b).reshape(-1), torch.maximum(a, b).reshape(-1)
    if a.dtype == torch.int64 and _eager(a) and left.numel():
        if vertex_count is None:
            low, high = torch.stack((left.amin(), right.amax())).tolist()
            pack = low >= 0 and high < 1 << 31
        else:
            pack = vertex_count <= 1 << 31
        if pack:
            keys = torch.unique(left.bitwise_left_shift_(32).bitwise_or_(right))
            return torch.stack((keys >> 32, keys & 0xFFFFFFFF), dim=-1)
    return torch.unique(torch.stack((left, right), dim=-1), dim=0)


def voxel_groups(coordinates: torch.Tensor) -> tuple[int, torch.Tensor]:
    """Number of distinct int32 triples and each row's index in lexicographic order."""
    if _fits(coordinates, -(1 << 20), 1 << 20):
        # Balanced 21-bit digits. The leading nonzero difference dominates all
        # lower digits, and even the largest magnitude fits a signed int64.
        x, y, z = coordinates.unbind(1)
        keys = ((x.long() << 21) + y) << 21
        groups, inverse = torch.unique(keys + z, return_inverse=True)
    else:
        groups, inverse = torch.unique(coordinates, dim=0, return_inverse=True)
    return groups.shape[0], inverse
