"""Connected parts of equal labels from their runs along the last axis: found on the device, linked on the CPU."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    import torch
else:
    torch = lazy("torch")


@dataclass(frozen=True)
class Parts:
    """The connected parts of a label volume, largest first (ties: first voxel first), and the runs they consist of.

    Attributes:
        shape: The volume's `(D, H, W)`.
        start: First flat voxel index of every run, in raster order.
        end: The index behind every run's last voxel.
        of: The part of every run.
        sizes: Voxels of every part.
        values: The label of every part.
    """

    shape: tuple[int, ...]
    start: np.ndarray
    end: np.ndarray
    of: np.ndarray
    sizes: np.ndarray
    values: np.ndarray

    def paint(self, value: np.ndarray, device: torch.device) -> torch.Tensor:
        """An int32 volume with `value[part]` at the voxels of every part, 0 elsewhere."""
        per_run = value.astype(np.int32)[self.of]
        used = per_run != 0
        ends = np.concatenate([self.start[used], self.end[used]])
        steps = np.concatenate([per_run[used], -per_run[used]])
        out = torch.zeros(int(np.prod(self.shape)) + 1, dtype=torch.int32, device=device)
        out.index_add_(0, torch.from_numpy(ends).to(device), torch.from_numpy(steps).to(device))
        return torch.cumsum(out, 0, dtype=torch.int32)[:-1].view(self.shape)  # prefix sums fill the runs


def parts(labels: torch.Tensor, connectivity: int) -> Parts:
    """The parts of every non-zero label of `[D, H, W]`; voxels of different labels never connect."""
    first, last = labels != 0, labels != 0
    change = labels[..., 1:] != labels[..., :-1]
    first[..., 1:] &= change
    last[..., :-1] &= change
    begins = torch.nonzero(first.reshape(-1))[:, 0]
    start, value = begins.cpu().numpy(), labels.reshape(-1)[begins].cpu().numpy()
    end = torch.nonzero(last.reshape(-1))[:, 0].cpu().numpy() + 1
    shape = tuple(labels.shape)
    root = _linked(start, end, value, shape, connectivity)
    roots, of = np.unique(root, return_inverse=True)  # a root is the part's first run
    sizes = np.bincount(of, weights=end - start, minlength=len(roots)).astype(np.int64)
    order = np.argsort(-sizes, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return Parts(shape, start, end, rank[of], sizes[order], value[roots[order]])


def _linked(
    start: np.ndarray, end: np.ndarray, value: np.ndarray, shape: tuple[int, ...], connectivity: int
) -> np.ndarray:
    """The first run of every run's part."""
    _, height, width = shape
    row = width + 1  # an empty voxel after every row and an empty row after every plane: no neighbours across them
    plane = row * (height + 1)
    lo = start + start // width + start // (width * height) * row
    hi = lo + (end - start)
    root = np.arange(len(start))
    diagonal = int(connectivity != 6)  # noqa: PLR2004 - faces only: the runs must overlap
    corner = int(connectivity == 26)  # noqa: PLR2004 - a change on all three axes
    steps = [(row, diagonal), (plane, diagonal)]
    if diagonal:
        steps += [(plane - row, corner), (plane + row, corner)]
    for offset, margin in steps:
        a, b = _links(lo, hi, offset, margin)
        same = value[a] == value[b]
        _merge(root, a[same], b[same])
    return root


def _links(start: np.ndarray, end: np.ndarray, offset: int, margin: int) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of touching runs in two rows. A run can bridge several disjoint runs in the preceding row."""
    lo = np.searchsorted(end, start - offset - margin, side="right")
    hi = np.searchsorted(start, end - offset + margin)
    count = hi - lo
    src = np.repeat(np.arange(len(start)), count)
    dst = lo[src] + np.arange(len(src)) - (count.cumsum() - count)[src]
    return src, dst


def _merge(parent: np.ndarray, src: np.ndarray, dst: np.ndarray) -> None:
    """Merge each touching pair toward its earlier run, compressing parent chains after each round."""
    a, b = parent[src], parent[dst]
    while np.any(a != b):
        different = a != b
        a, b = a[different], b[different]
        np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))
        while not np.array_equal(parent, shorter := parent[parent]):
            parent[:] = shorter
        a, b = parent[a], parent[b]
