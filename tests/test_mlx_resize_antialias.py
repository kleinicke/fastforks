"""`shared.mlx_resize`: the antialiased resizes and `bilinear` against torch's `F.interpolate`."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytest.importorskip("mlx.core")  # the MLX modules import mlx at module level: skip the file on machines without it
from fastforks.depth.models.moge import params as moge_params  # noqa: E402
from fastforks.shared import mlx_bilinear, mlx_resize  # noqa: E402

SIZES = [
    ((1080, 1920), (322, 322)),
    ((97, 131), (40, 61)),
    ((64, 80), (37, 53)),
    ((48, 48), (60, 60)),
    ((333, 77), (322, 322)),
]


@pytest.mark.mlx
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


@pytest.mark.mlx
@pytest.mark.parametrize(("src", "dst"), [*SIZES, ((3000, 400), (518, 70)), ((37, 37), (37, 53)), ((2, 3), (28, 42))])
def test_mlx_antialias_bicubic_is_torch_bit_for_bit(src: tuple[int, int], dst: tuple[int, int]) -> None:
    mx = pytest.importorskip("mlx.core")
    x = np.random.default_rng(4).random((2, 3, *src), dtype=np.float32) * 7 - 2
    want = torch.nn.functional.interpolate(
        torch.from_numpy(x), dst, mode="bicubic", align_corners=False, antialias=True
    )
    np.testing.assert_array_equal(np.asarray(mlx_resize.antialias_bicubic(mx.array(x), dst)), want.numpy())


@pytest.mark.mlx
@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize(("src", "dst"), [*SIZES, ((2, 3), (28, 42)), ((37, 53), (200, 300))])  # torch's two kernels
def test_mlx_bilinear_is_torch_bit_for_bit(src: tuple[int, int], dst: tuple[int, int], channels: int) -> None:
    mx = pytest.importorskip("mlx.core")
    x = np.random.default_rng(5).random((2, channels, *src), dtype=np.float32) * 7 - 2
    want = torch.nn.functional.interpolate(torch.from_numpy(x), dst, mode="bilinear", align_corners=False)
    np.testing.assert_array_equal(np.asarray(mlx_resize.bilinear(mx.array(x), dst)), want.numpy())


@pytest.mark.mlx
@pytest.mark.parametrize(("n_in", "n_out"), [(97, 40), (131, 56), (97, 41), (700, 518), (24, 32), (37, 53)])
def test_host_bicubic_is_torch_bit_for_bit(n_in: int, n_out: int) -> None:
    x = np.random.default_rng(6).random((1, 1, n_in, 5), dtype=np.float32) * 7 - 2
    want = torch.nn.functional.interpolate(
        torch.from_numpy(x), (n_out, 5), mode="bicubic", align_corners=False, antialias=True
    )
    np.testing.assert_array_equal(mlx_resize.antialias_host(x, (n_out, 5), "bicubic"), want.numpy())


@pytest.mark.mlx
@pytest.mark.parametrize("band", [1, 800, 1 << 22])
def test_host_bicubic_in_bands(band: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mlx_resize, "_AA_BAND", band)
    x = np.random.default_rng(7).random((2, 3, 97, 131), dtype=np.float32) * 7 - 2
    want = torch.nn.functional.interpolate(
        torch.from_numpy(x), (40, 56), mode="bicubic", align_corners=False, antialias=True
    )
    np.testing.assert_array_equal(mlx_resize.antialias_host(x, (40, 56), "bicubic"), want.numpy())


@pytest.mark.mlx
@pytest.mark.parametrize("channels", [4, 7])
@pytest.mark.parametrize(
    ("src", "dst"),
    [((480, 640), (720, 1280)), ((592, 1040), (480, 640)), ((720, 960), (720, 1601)), ((928, 672), (1501, 672))],
)
def test_mlx_resize_per_pixel_is_the_matrix_resize(src: tuple[int, int], dst: tuple[int, int], channels: int) -> None:
    mx = pytest.importorskip("mlx.core")
    x = mx.array(np.random.default_rng(8).random((2, *src, channels), dtype=np.float32) * 7 - 2)
    np.testing.assert_array_equal(
        np.asarray(mlx_bilinear.resize_pixels(x, dst)), np.asarray(mlx_bilinear.resize(x, dst))
    )


@pytest.mark.mlx
def test_moge_finish_in_bands(monkeypatch: pytest.MonkeyPatch) -> None:
    maps = np.random.default_rng(9).standard_normal((2, 37, 53, 7)).astype(np.float32)
    maps[..., 2] += 1  # depths in front of the camera
    scale = np.array([1.5, 0.5], np.float32)
    want = moge_params.finish(maps, scale, (37, 53), None, normals=True)
    monkeypatch.setattr(moge_params, "_BAND", 3 * 53)
    got = moge_params.finish(maps, scale, (37, 53), None, normals=True)
    assert set(got) == set(want) == {"depth", "points", "mask", "intrinsics", "normals"}
    for k in want:
        np.testing.assert_array_equal(got[k], want[k])


@pytest.mark.mlx
@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
@pytest.mark.parametrize(
    ("n_in", "n_out"),
    [(1, 1), (7, 3), (16, 5), (100, 64), (480, 518), (1281, 224), (1920, 1022), (3000, 1024), (48, 60)],
)
def test_window_taps_are_the_dense_matrix_taps(n_in: int, n_out: int, mode: str) -> None:
    """The taps built from the windows are byte for byte those found in the dense weight matrix."""
    want_idx, want_wt = mlx_resize._taps(mlx_resize.antialias_weights(n_in, n_out, mode, in_order=mode == "bilinear"))
    idx, wt = mlx_resize._window_taps(n_in, n_out, mode, in_order=mode == "bilinear")
    np.testing.assert_array_equal(idx, want_idx)
    assert wt.tobytes() == np.ascontiguousarray(want_wt, np.float32).tobytes()
