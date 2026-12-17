"""Connected components of CPU masks, using runs of foreground voxels along the last axis."""

from __future__ import annotations

import numpy as np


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


def components(mask: np.ndarray, connectivity: int) -> np.ndarray:
    """Label a nonempty 3D boolean mask by decreasing component size, breaking ties in raster order."""
    depth, height, width = mask.shape
    # Each row begins and ends in background. The two transitions of a run give its half-open interval.
    edges = np.empty((depth, height, width + 1), dtype=bool)
    edges[..., 0], edges[..., -1] = mask[..., 0], mask[..., -1]
    np.not_equal(mask[..., :-1], mask[..., 1:], out=edges[..., 1:-1])
    bounds = np.flatnonzero(edges)
    del edges
    row = width + 1
    plane = row * (height + 1)
    # Leave an empty row between planes so a neighbour search cannot wrap into the next slice.
    padded = bounds + (bounds // (row * height)) * row
    start, end = padded[::2], padded[1::2]
    # Only keep one direction's links in memory. Face neighbours must overlap along x.
    diagonal = int(connectivity != 6)  # noqa: PLR2004 - faces only
    roots = np.arange(len(start))
    if height > 1:
        _merge(roots, *_links(start, end, row, diagonal))
    if depth > 1:
        _merge(roots, *_links(start, end, plane, diagonal))
        if diagonal and height > 1:
            corner = int(connectivity == 26)  # noqa: PLR2004 - a change on all three axes
            for delta in (-row, row):
                _merge(roots, *_links(start, end, plane + delta, corner))
    sizes = np.bincount(roots, weights=end - start)
    rank = np.empty(len(sizes), dtype=np.int32)
    rank[np.argsort(-sizes, kind="stable")] = np.arange(1, len(sizes) + 1)
    labels = rank[roots]
    # Scatter signed endpoints. Prefix sums fill all runs, with no index per foreground voxel.
    out = np.zeros(mask.shape, dtype=np.int32)
    begins = bounds[::2] - bounds[::2] // row
    stops = begins + (end - start)
    inside = stops % width != 0
    out.ravel()[begins] = labels
    out.ravel()[stops[inside]] = -labels[inside]
    np.cumsum(out, axis=-1, dtype=np.int32, out=out)
    return out
