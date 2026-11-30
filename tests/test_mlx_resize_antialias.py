"""`shared.mlx_resize.antialias` / `antialias_host` against torch's `F.interpolate(..., antialias=True)`."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytest.importorskip("mlx.core")  # the MLX modules import mlx at module level: skip the file on machines without it
from fastforks.shared import mlx_resize  # noqa: E402

SIZES = [
    ((1080, 1920), (322, 322)),
    ((97, 131), (40, 61)),
    ((64, 80), (37, 53)),
    ((48, 48), (60, 60)),
    ((333, 77), (322, 322)),
]


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
@pytest.mark.parametrize(("src", "dst"), SIZES)
def test_host_matches_torch(src: tuple[int, int], dst: tuple[int, int], mode: str) -> None:
    x = np.random.default_rng(0).random((2, 3, *src), dtype=np.float32)
    want = torch.nn.functional.interpolate(torch.from_numpy(x), dst, mode=mode, align_corners=False, antialias=True)
    np.testing.assert_allclose(mlx_resize.antialias_host(x, dst, mode), want.numpy(), atol=1e-5)


@pytest.mark.mlx
@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
@pytest.mark.parametrize(("src", "dst"), SIZES)
def test_mlx_matches_torch(src: tuple[int, int], dst: tuple[int, int], mode: str) -> None:
    mx = pytest.importorskip("mlx.core")
    x = np.random.default_rng(1).random((2, 3, *src), dtype=np.float32)
    want = torch.nn.functional.interpolate(torch.from_numpy(x), dst, mode=mode, align_corners=False, antialias=True)
    got = np.asarray(mlx_resize.antialias(mx.array(x), dst, mode))
    np.testing.assert_allclose(got, want.numpy(), atol=1e-5)
