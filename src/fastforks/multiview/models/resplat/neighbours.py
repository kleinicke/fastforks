"""Exact nearest neighbours for ReSplat point transformers using portable PyTorch operations."""

from __future__ import annotations

import torch

_LEAF_SIZE = 64
_CANDIDATE_LEAVES = 32
_DISTANCE_BUDGET = 8 * 1024**2  # scalar pairs per pass, allowing three float32 coordinate differences per pair
_RETRY_LEAVES = 48


def _partition(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build balanced leaves by splitting every node along its widest axis, one tree level at a time."""
    n = len(points)
    levels = (max(1, n // _LEAF_SIZE) - 1).bit_length()
    leaves = 1 << levels
    # Keep node sizes uniform. The extra rows participate in partitioning only, never in the final top-k.
    order = torch.arange(leaves * -(-n // leaves), device=points.device)
    padded = points[order % n]
    for depth in range(levels):
        rows = order.view(1 << depth, -1)
        cloud = padded[rows]
        axis = (cloud.amax(1) - cloud.amin(1)).argmax(-1)
        values = cloud.gather(2, axis[:, None, None].expand(-1, rows.shape[1], 1)).squeeze(-1)
        order = rows.gather(1, values.argsort(1))
    grid = order.view(leaves, -1)
    cloud = padded[grid]
    return grid, cloud.amin(1), cloud.amax(1)


def _bounds(query: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Squared gap between each query box and leaf. Every point pair is at least this far apart."""
    lo, hi = query.amin(1), query.amax(1)
    gap = torch.maximum(low[:, 0] - hi[:, None, 0], lo[:, None, 0] - high[:, 0]).clamp_min_(0)
    distance = gap.square_()
    for axis in (1, 2):
        gap = torch.maximum(low[:, axis] - hi[:, None, axis], lo[:, None, axis] - high[:, axis]).clamp_min_(0)
        distance.add_(gap.square_())
    return distance


def _search(
    points: torch.Tensor,
    tree: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    queries: torch.Tensor,
    limit: int,
    result: torch.Tensor,
) -> torch.Tensor:
    """Search the nearest leaves and return just the query indices that need a tighter bound."""
    n = len(points)
    grid, low, high = tree
    width = min(limit, len(grid))
    step = max(1, _DISTANCE_BUDGET // max(len(grid), width * grid.shape[1] * queries.shape[1]))
    uncertain = torch.zeros_like(queries, dtype=torch.bool)
    for start in range(0, len(queries), step):
        ids = queries[start : start + step]
        query = points[ids % n]
        bounds = _bounds(query, low, high)
        distances, indices = bounds.topk(min(width + 1, len(grid)), dim=1, largest=False)
        del bounds
        candidates = grid[indices[:, :width]].flatten(1, 2)
        d = (points[candidates % n][:, None] - query[:, :, None]).square_().sum(-1)
        if grid.numel() > n:
            d.masked_fill_(candidates[:, None] >= n, torch.inf)
        values, local = d.topk(result.shape[1], largest=False)
        del d
        result[ids] = candidates.gather(1, local.flatten(1)).view_as(local)
        last = values[:, :, -1]
        redo = last.isinf()  # overflow or too few unpadded candidates
        if width < len(grid):
            # Leave a rounding margin on the first excluded box. Equal distances may pick either neighbour.
            redo |= last > distances[:, None, -1] * (1 - 1e-6)
        uncertain[start : start + step] = redo
    return queries[uncertain & (queries < n)]


def neighbours(k: int, points: torch.Tensor) -> torch.Tensor:
    """Find k nearest neighbours including self for finite [N, 3] points, with k up to 16.

    Search entire leaves together first. Retry uncertain points individually so a distant corner of a
    query box cannot force a large region to be explored. Finish any remaining queries by brute force.
    """
    with torch.autocast(points.device.type, enabled=False):
        points = points.float()
        tree = _partition(points)
        grid = tree[0]
        result = grid.new_empty((grid.numel(), k))
        retry = _search(points, tree, grid, _CANDIDATE_LEAVES, result)
        if len(retry):
            retry = _search(points, tree, retry[:, None], _RETRY_LEAVES, result)
        step = max(1, _DISTANCE_BUDGET // len(points))
        for start in range(0, len(retry), step):
            ids = retry[start : start + step]
            d = (points[None] - points[ids, None]).square_().sum(-1)
            result[ids] = d.topk(k, dim=1, largest=False).indices
        return result[: len(points)]


# The query batches and their retry counts depend on the scene. The result always has N rows and k
# columns. Show Inductor just that shape so it need not unroll the search or recompile for each cloud.
compiled_neighbours = torch.library.custom_op("fastforks::resplat_neighbours", mutates_args=())(neighbours)


@compiled_neighbours.register_fake
def _(k: int, points: torch.Tensor) -> torch.Tensor:
    return points.new_empty((points.shape[0], k), dtype=torch.long)
