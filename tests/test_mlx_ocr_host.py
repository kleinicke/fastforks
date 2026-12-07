"""MLX OCR: the Metal pixel steps against `ocr._host` (bit for bit), the any-size kernels and PP-OCRv6's mean."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

if importlib.util.find_spec("mlx") is None:
    pytest.skip("no mlx", allow_module_level=True)

from fastforks._core.mlx import mx
from fastforks.kernels.graph_mlx import ops
from fastforks.ocr import _host, _mlx_host
from fastforks.ocr.models.ppocrv6 import mlx_net

# axis-aligned wide, tilted, tall (rotated after the warp) and partly outside the image
QUADS = np.array(
    [
        [[10, 12], [200, 12], [200, 40], [10, 40]],
        [[30, 60], [180, 75], [176, 108], [26, 93]],
        [[210, 10], [232, 10], [232, 120], [210, 120]],
        [[-6, 100], [90, 98], [91, 133], [-5, 135]],
    ],
    np.float32,
)


# sizes: shrunk, kept (OpenCV's copy), exact 2x (its area mean) and enlarged detector inputs
@pytest.mark.parametrize(("height", "width"), [(137, 250), (128, 256), (8000, 4096), (40, 700)])
def test_det_input_equals_host(height: int, width: int) -> None:
    bgr = np.random.default_rng(height).integers(0, 256, (1, 3, height, width), dtype=np.uint8)
    got = np.array(_mlx_host.det_input(bgr))
    np.testing.assert_array_equal(got.transpose(0, 3, 1, 2), _host.det_input(bgr))


@pytest.mark.parametrize("threaded", [1 << 30, 0])  # the crop coordinates in this thread, and on the pool
def test_line_crops_rec_batches_and_ctc_equal_host(threaded: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_mlx_host, "_THREADED", threaded)
    bgr = np.random.default_rng(0).integers(0, 256, (1, 3, 137, 250), dtype=np.uint8)
    want = _host.line_crops(bgr, QUADS)
    got = _mlx_host.line_crops(bgr, QUADS)
    assert len(got) == len(want)
    for i, crop in enumerate(want):
        np.testing.assert_array_equal(got.crop(i), crop.reshape(got.crop(i).shape))
    batches = zip(_mlx_host.rec_batches(got, 3), _host.rec_batches(want, 3), strict=True)
    for (ids, x), (ids_host, x_host) in batches:
        assert ids == ids_host
        np.testing.assert_array_equal(np.array(x).transpose(0, 3, 1, 2), x_host)
    probs = np.random.default_rng(1).random((2, 5, 11), dtype=np.float32)
    for a, b in zip(_mlx_host.ctc_best(mx.array(probs)), _host.ctc_best(probs), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(("height", "width", "stride"), [(9, 31, (1, 1)), (24, 40, (2, 2)), (3, 5, (2, 1))])
def test_depthwise_one_pipeline_serves_every_size(height: int, width: int, stride: tuple[int, int]) -> None:
    mx.random.seed(0)
    x = mx.random.normal((2, height, width, 16))
    w = mx.random.normal((5, 5, 16)) * 0.1
    b = mx.random.normal((16,))
    got = ops.depthwise(x, w, b, stride, (2, 2), (1, 1))
    want = mx.conv2d(x, w.transpose(2, 0, 1)[..., None], stride=stride, padding=2, groups=16) + b
    assert got.shape == want.shape
    assert float(mx.abs(got - want).max()) <= 1e-5


@pytest.mark.parametrize("rows", [3, 70])
def test_row_layer_norm_any_row_count(rows: int) -> None:
    mx.random.seed(0)
    x = mx.random.normal((2, rows, 96))
    w, b = mx.random.normal((96,)), mx.random.normal((96,))
    got = ops.row_layer_norm(x, w, b, 1e-5)
    assert float(mx.abs(got - mx.fast.layer_norm(x, w, b, 1e-5)).max()) <= 1e-5


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_ppocrv6_mean_is_x_mean_for_any_size(dtype: mx.Dtype) -> None:
    mean = mx.compile(lambda x: mlx_net._mean(x, (1, 2), keepdims=True), shapeless=False)
    for height, width in ((7, 11), (48, 321)):
        mx.random.seed(width)
        x = mx.random.uniform(shape=(2, height, width, 8)).astype(dtype)
        want = x.astype(mx.float32).mean(axis=(1, 2), keepdims=True).astype(dtype)
        np.testing.assert_array_equal(np.array(mean(x)), np.array(want))


def test_line_crops_of_no_quads() -> None:
    """A page without text has no crops (ppocrv5 crashed on one)."""
    assert _host.line_crops(np.zeros((1, 3, 8, 8), np.uint8), np.zeros((0, 4, 2), np.float32)) == []
