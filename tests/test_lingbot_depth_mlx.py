"""LingBot-Depth's hand-written MLX network: the host helpers against the PyTorch ones they replace."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("mlx.core")  # the MLX modules import mlx at module level: skip the file on machines without it
from fastforks.depth.models.lingbot_depth import mlx_net, model

_SIZES = [(251, 333), (480, 640), (97, 53), (1080, 1920), (14, 14), (700, 1)]


@pytest.mark.parametrize("size", _SIZES)
def test_depth_input_matches_torch(size: tuple[int, int]) -> None:
    h, w = size
    g = torch.Generator().manual_seed(0)
    d = torch.rand(2, 1, h, w, generator=g) * 10
    d[0, 0, ::3] = 0
    d.view(2, -1)[:, ::7] = float("nan")
    d.view(2, -1)[1, 1::11] = float("inf")
    d.view(2, -1)[1, 2::13] = 0.005  # below the minimum
    d.view(2, -1)[0, 3::17] = 1.0  # log 1 = 0: counts as missing in the token test
    rows, cols = mlx_net.grid(h, w, 9)
    logd, tok = model.depth_input(d, rows, cols)
    cells, tok_np = mlx_net.depth_input(d.numpy(), rows, cols)
    want = logd.view(2, rows, model.PATCH, cols, model.PATCH).permute(0, 1, 3, 2, 4).reshape(2, rows * cols, -1)
    np.testing.assert_allclose(cells, want.numpy(), rtol=1e-6, atol=1e-6)
    assert np.array_equal(tok_np, tok.numpy())


@pytest.mark.parametrize(("n", "m"), [(251, 1176), (333, 1568), (1080, 700), (97, 98), (5, 3), (1, 14), (700, 700)])
def test_nearest_index_matches_torch(n: int, m: int) -> None:
    src = torch.arange(n, dtype=torch.float32).view(1, 1, n, 1)
    want = F.interpolate(src, (m, 1), mode="nearest").flatten().long().numpy()
    assert np.array_equal(mlx_net.nearest_index(n, m), want)


@pytest.mark.parametrize("exp", [False, True])
@pytest.mark.parametrize("size", [(251, 333), (480, 640)])
def test_finish_matches_torch(size: tuple[int, int], *, exp: bool) -> None:
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    from fastforks._core.mlx import mx  # noqa: PLC0415

    g = torch.Generator().manual_seed(1)
    depth = torch.randn(2, 1, 40, 52, generator=g)
    mask = torch.randn(2, 1, 40, 52, generator=g)
    want = model.finish(depth, mask, size, exp=exp)
    got_d, got_m = mlx_net.finish(
        mx.array(depth.permute(0, 2, 3, 1).numpy()), mx.array(mask.permute(0, 2, 3, 1).numpy()), size, exp=exp
    )
    np.testing.assert_allclose(
        np.asarray(got_d).reshape(want["depth"].shape), want["depth"].numpy(), rtol=1e-4, atol=1e-5
    )
    assert float(np.mean(np.asarray(got_m).reshape(want["mask"].shape) != want["mask"].numpy())) < 1e-3
