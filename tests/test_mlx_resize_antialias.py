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


@pytest.mark.mlx
@pytest.mark.parametrize("src", [(1, 1), (1, 2), (2, 3), (97, 131)])
def test_mlx_bicubic_of_a_tiny_image_matches_torch(src: tuple[int, int]) -> None:
    """MLX binds an input of a few values as `constant`: the kernel must not take a `device` pointer into it."""
    mx = pytest.importorskip("mlx.core")
    x = np.random.default_rng(2).random((1, 3, *src), dtype=np.float32)
    want = torch.nn.functional.interpolate(torch.from_numpy(x), (28, 42), mode="bicubic", align_corners=False)
    got = np.asarray(mlx_resize.bicubic(mx.array(x), (28, 42)))
    np.testing.assert_array_equal(got, want.numpy())


@pytest.mark.mlx
@pytest.mark.parametrize("src", [(1, 1), (2, 3), (37, 53)])
@pytest.mark.parametrize("dst", [(28, 42), (200, 300)])  # torch's two CPU kernels
def test_mlx_bilinear_aligned_of_a_tiny_map_matches_torch(src: tuple[int, int], dst: tuple[int, int]) -> None:
    mx = pytest.importorskip("mlx.core")
    x = np.random.default_rng(3).random((1, 3, *src), dtype=np.float32)
    want = torch.nn.functional.interpolate(torch.from_numpy(x), dst, mode="bilinear", align_corners=True)
    got = np.asarray(mlx_resize.bilinear_aligned(mx.array(x), dst))
    np.testing.assert_array_equal(got, want.numpy())
