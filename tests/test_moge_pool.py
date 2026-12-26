"""MoGe 3 pooling keeps batch boundaries, stable child order and the matching skip on the way up."""

from __future__ import annotations

import pytest
import torch

from fastforks.depth.models.moge.sparse import Level, Pool, SparseKernels, _segment_mean, _unpool, pool_level
from fastforks.kernels import sparse_conv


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
        assert level.coords is not None
        for i, (batch, row, col, depth) in enumerate(level.coords.tolist()):
            groups.setdefault((batch, row // 2, col // 2, depth // 2), []).append(i)
        keys = sorted(groups)
        pool = pool_level(level, Level)
        assert pool.level.coords is not None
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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_finest_level(device: str) -> None:
    """The pixels' voxels, given by their z bins alone, pool like the same voxels given by their coordinates."""
    gen = torch.Generator().manual_seed(0)
    z = torch.randint(0, 5, (2, 5, 7), generator=gen)
    coords = torch.cat([torch.ones_like(z).nonzero(), z.view(-1, 1)], 1).to(device)
    got = pool_level(Level(None, (5, 7, 5), zbins=z.to(device)), Level)
    expected = pool_level(Level(coords, (5, 7, 5)), Level)
    for name in ("parent", "order", "offsets"):
        assert torch.equal(getattr(got, name), getattr(expected, name))
    assert got.level.coords is not None
    assert expected.level.coords is not None
    assert torch.equal(got.level.coords, expected.level.coords)


@pytest.mark.gpu
@pytest.mark.parametrize("c", [32, 96])
def test_kernels(c: int) -> None:
    """The fused passes: the mean of fp32 sums rounded once, and upsampling + skip bit for bit."""
    gen = torch.Generator(device="cuda").manual_seed(5)
    counts = torch.randint(1, 9, (3001,), device="cuda", generator=gen)
    n = int(counts.sum())
    order = torch.randperm(n, device="cuda", generator=gen)
    parent = torch.empty_like(order)
    parent[order] = torch.arange(len(counts), device="cuda").repeat_interleave(counts)
    x, skip = torch.randn(2, n, c, device="cuda", generator=gen).half().unbind(0)
    offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
    kern = SparseKernels(sparse_conv.load(x.device), torch.nn.Module())
    got = kern.pool(x, Pool(Level(x, (1, 1, 1)), parent, order, offsets))
    sums = torch.zeros(len(counts), c, dtype=torch.float64, device="cuda").index_add_(0, parent, x.double())
    torch.testing.assert_close(got, (sums / counts[:, None]).half(), atol=0, rtol=0)
    expected = _unpool(got, parent, skip)
    torch.testing.assert_close(kern.unpool(got, parent, skip), expected, atol=0, rtol=0)
