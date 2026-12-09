"""Weight-free: SAM 3D Body's crops of an empty person box stay finite (PyTorch and MLX)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fastforks.pose.models.sam3dbody import pipeline

BOXES = np.array([[40.0, 50.0, 40.0, 50.0], [10.0, 20.0, 110.0, 220.0]], np.float32)
K = np.array(((500.0, 0.0, 160.0), (0.0, 500.0, 120.0), (0.0, 0.0, 1.0)), np.float32)


def test_an_empty_box_gives_finite_crops_and_rays():
    where = pipeline.region(torch.from_numpy(BOXES), 1.25)
    assert where.side.tolist() == [1.0, 250.0]
    view, condition = pipeline.rays(torch.from_numpy(K), where)
    assert torch.isfinite(where.affine).all()
    assert torch.isfinite(view).all()
    assert torch.isfinite(condition).all()


@pytest.mark.mlx
def test_the_mlx_crops_equal_the_torch_ones():
    pytest.importorskip("mlx.core")
    from fastforks.pose.models.sam3dbody import mlx  # noqa: PLC0415 - needs MLX

    want = pipeline.region(torch.from_numpy(BOXES), 1.25)
    got = mlx.region(BOXES, 1.25)
    for name, value in want._asdict().items():
        np.testing.assert_array_equal(getattr(got, name), value.numpy(), err_msg=name)
    for a, b in zip(mlx.rays(K, got), pipeline.rays(torch.from_numpy(K), want), strict=True):
        np.testing.assert_allclose(a, b.numpy(), rtol=1e-6)
