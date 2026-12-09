"""NLF's crop sampling of cameras that look past the image (very large boxes): black there, never NaN."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fastforks.pose.models.nlf import host, model  # noqa: E402 - after the torch skip


@pytest.mark.parametrize("homography", [np.zeros((3, 3)), np.diag([1e9, 1e9, 1.0]), np.diag([1.0, 1.0, 1e-30])])
def test_sample_of_rays_without_a_finite_pixel(homography: np.ndarray) -> None:
    levels = model.pyramid(torch.ones(1, 3, 8, 8))
    cameras = host.Crops(homography[None].astype(np.float32), np.zeros(1, np.int64), None, None)
    crops = model.sample(levels, cameras)
    assert torch.isfinite(crops).all()
    assert crops[0, :, -1, -1].eq(0).all()


@pytest.mark.mlx
@pytest.mark.parametrize("homography", [np.zeros((3, 3)), np.diag([1e9, 1e9, 1.0]), np.diag([1.0, 1.0, 1e-30])])
def test_mlx_sample_of_rays_without_a_finite_pixel(homography: np.ndarray) -> None:
    pytest.importorskip("mlx.core")
    from fastforks.pose.models.nlf import mlx as net  # noqa: PLC0415 - needs the mlx extra

    levels = net.pyramid(np.ones((1, 3, 8, 8), np.float32))
    cameras = host.Crops(homography[None].astype(np.float32), np.zeros(1, np.int64), None, None)
    crops = np.asarray(net.sample(levels, cameras))
    assert np.isfinite(crops).all()
    assert (crops[0, -1, -1] == 0).all()
