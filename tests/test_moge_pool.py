"""MoGe 3: pooling keeps batch boundaries, stable child order and the matching skip on the way up; the sparse conv."""

from __future__ import annotations

import pytest
import torch

from fastforks.depth.models.moge.sparse import (
    Level,
    Pool,
    SparseKernels,
    SubmConv3d,
    _grid_coords,
    _segment_mean,
    _unpool,
    pool_level,
    sparse_level,
    subm_conv,
)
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


@pytest.mark.gpu
@pytest.mark.parametrize(("c", "size"), [(32, (1, 45, 70)), (64, (2, 33, 40)), (128, (1, 24, 37)), (256, (1, 9, 7))])
@pytest.mark.parametrize("grid", [True, False])
@pytest.mark.parametrize("rough", [0.5, 4.0])
def test_sparse_conv(c: int, size: tuple[int, int, int], *, grid: bool, rough: float) -> None:
    """The kernels' conv, plain and with its epilogue, against PyTorch in fp32: smooth and rough depths, both levels."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(c)
    b, h, w = size
    z = (torch.randn(size, device=dev, generator=gen) * rough + torch.arange(w, device=dev) / 6 + 20).round().long()
    conv = SubmConv3d(c, c).to(dev)
    for p in conv.parameters():
        torch.nn.init.normal_(p, std=0.05, generator=gen)
    weight, bias = conv.weight.detach().float(), conv.bias.detach().float()
    n = b * h * w
    x, res = (torch.randn(2, n, c, device=dev, generator=gen) / 2).half().unbind(0)
    extent = (h, w, int(z.max()) + 1)
    coords = _grid_coords(z)
    kern = SparseKernels(sparse_conv.load(dev), torch.nn.ModuleList([conv.half()]))
    level = kern.grid_level(z) if grid else kern.sparse_level(coords, extent)
    ref = subm_conv(x.float(), sparse_level(coords, extent), weight.half().float(), bias.half().float())
    with torch.inference_mode():
        plain = kern.conv(x, level, conv)
        full = kern.conv(x, level, conv, act=True, res=res)
    scale = ref.abs().mean().item()
    assert (plain.float() - ref).abs().mean().item() < 2e-3 * scale
    assert (full.float() - torch.nn.functional.silu(ref + res.float())).abs().mean().item() < 2e-3 * scale
