"""MoGe 3 pooling keeps batch boundaries, stable child order and the matching skip on the way up."""

from __future__ import annotations

import pytest
import torch

from fastforks.depth.models.moge.sparse import Level, _segment_mean, pool_level


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_voxel_groups(device: str, dtype: torch.dtype) -> None:
    """Compare two successive irregular levels against a direct grouping of source rows."""
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 2, 0],
            [0, 1, 0, 1],
            [0, 1, 3, 5],
            [0, 2, 4, 6],
            [1, 0, 0, 1],
            [1, 0, 1, 0],
            [1, 2, 4, 6],
        ],
        device=device,
    )
    x = torch.arange(len(coords) * 5, device=device, dtype=dtype).reshape(-1, 5)
    level = Level(coords, (3, 5, 7))
    for _ in range(2):
        groups: dict[tuple[int, ...], list[int]] = {}
        for i, (batch, row, col, depth) in enumerate(level.coords.tolist()):
            groups.setdefault((batch, row // 2, col // 2, depth // 2), []).append(i)
        keys = sorted(groups)
        pool = pool_level(level, Level)
        assert pool.level.coords.tolist() == [list(key) for key in keys]
        assert pool.offsets.diff().tolist() == [len(groups[key]) for key in keys]
        assert pool.order.tolist() == [i for key in keys for i in groups[key]]
        out = _segment_mean(x, pool)
        counts = torch.tensor([len(groups[key]) for key in keys], device=device)
        expected = torch.segment_reduce(x[pool.order], "mean", lengths=counts)  # ty: ignore[unresolved-attribute]
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        for group, key in enumerate(keys):
            indices = groups[key]
            assert pool.parent[indices].tolist() == [group] * len(indices)
            torch.testing.assert_close(out[group], x[indices].mean(0))
        level, x = pool.level, out
