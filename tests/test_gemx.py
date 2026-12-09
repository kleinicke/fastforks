"""Weight-free checks of GEM-X Body Pose's host arithmetic (NumPy) against OpenCV 4.10 and the PyTorch head's."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from fastforks.pose.models.gemx import host, net

# sha256 of OpenCV 4.10.0's warpAffine crops of `_image` for `SQUARES`, made with upstream's float32 matrix
CROPS_SHA256 = "59a67122f158f6603cd2394a29505edc682bd6686e884cab506704b720b7e136"
SQUARES = np.array([[201.37, 149.91, 311.7], [200.2, 150.7, 90.3], [10.0, 280.5, 512.0]], np.float32)


def _image() -> np.ndarray:
    y, x, c = np.mgrid[0:300, 0:400, 0:3]
    return ((y * 37 + x * 91 + c * 53) % 256).astype(np.uint8)


def test_crops_equal_opencv_4():
    crops = b"".join(host.crop(_image(), s).tobytes() for s in SQUARES)
    assert hashlib.sha256(crops).hexdigest() == CROPS_SHA256


def test_prepare_normalises_the_crops():
    got = host.prepare(_image(), SQUARES)
    assert got.shape == (3, 3, host.SIZE, host.SIZE)
    assert got.dtype == np.float32
    want = (host.crop(_image(), SQUARES[1]).astype(np.float32) / np.float32(255) - host.MEAN) / host.STD
    np.testing.assert_array_equal(got[1], want.transpose(2, 0, 1))


def test_square_boxes_fit_a_3_to_4_person_box():
    boxes = np.array([[10.0, 20.0, 40.0, 100.0], [0.0, 0.0, 90.0, 40.0]], np.float32)
    # tall: the height decides (80 * 1.2); wide: the width over 0.75 does (90 / 0.75 * 1.2)
    np.testing.assert_allclose(host.square_boxes(boxes), [[25.0, 60.0, 96.0], [45.0, 20.0, 144.0]], rtol=1e-6)


def test_an_empty_box_still_has_a_crop():
    squares = host.square_boxes(np.array([[40.0, 50.0, 40.0, 50.0]], np.float32))
    np.testing.assert_array_equal(squares, [[40.0, 50.0, host.MIN_SIDE]])
    assert host.prepare(_image(), squares).shape == (1, 3, host.SIZE, host.SIZE)


def test_camera_arithmetic_equals_the_heads():
    squares = np.array([[310.5, 200.25, 420.0], [-12.0, 700.0, 33.5]], np.float32)
    k = host.cameras(640, 480, 2)
    camera = np.array([[0.9, 0.1, -0.2], [0.25, -1.5, 0.75]], np.float32)
    t = torch.from_numpy
    np.testing.assert_array_equal(host.cliff_features(squares, k), net.cliff_features(t(squares), t(k)).numpy())
    np.testing.assert_array_equal(
        host.translation(camera, squares, k), net.translation(t(camera), t(squares), t(k)).numpy()
    )


def test_folded_head_equals_the_plain_head():
    torch.manual_seed(0)
    head = net.BodyHead()
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(0, 0.03)
    context, cliff = torch.randn(2, 6, net.CONTEXT), torch.randn(2, net.CLIFF)
    with torch.inference_mode():
        want = head(context, cliff)
        for layer in head.layers:
            layer.folded = True
        got = head(context, cliff)
    for name, value in want._asdict().items():
        # float32 up to summation order: the 6D -> matrix step amplifies it to 3.3e-5 on Apple Silicon CPUs
        # (in float64 both paths agree to 1e-13)
        torch.testing.assert_close(getattr(got, name), value, atol=1e-4, rtol=1e-5, msg=name)


@pytest.mark.mlx
def test_mlx_head_equals_the_torch_head():
    mx = pytest.importorskip("mlx.core")
    from fastforks.pose.models.gemx import mlx_net  # noqa: PLC0415 - needs MLX

    torch.manual_seed(0)
    head = net.BodyHead()
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(0, 0.03)
    context, cliff = torch.randn(2, 6, net.CONTEXT), torch.randn(2, net.CLIFF)
    with torch.inference_mode():
        want = head(context, cliff)
    params = mlx_net.prepare({k: v.numpy() for k, v in head.state_dict().items()})
    got = mlx_net.forward(params, mx.array(context.numpy()), mx.array(cliff.numpy()))
    for name, value in want._asdict().items():
        np.testing.assert_allclose(np.array(got[name]), value.numpy(), atol=2e-4, err_msg=name)


@pytest.mark.mlx
def test_mlx_crops_equal_the_numpy_crops():
    mx = pytest.importorskip("mlx.core")
    from fastforks.pose.models.gemx import mlx  # noqa: PLC0415 - needs MLX

    # beyond the shared squares: partly and entirely outside the image, and an enlarged few-pixel one
    outside = [[-500.0, -400.0, 64.0], [399.4, 299.6, 700.0], [120.3, 80.9, 1.0]]
    squares = np.concatenate((SQUARES, np.array(outside, np.float32)))
    batched = (_image().transpose(2, 0, 1)[None] / np.float32(255)).astype(np.float32)
    pixels = mlx.frame(batched)
    np.testing.assert_array_equal(np.array(pixels), host.frame(batched))
    np.testing.assert_array_equal(np.array(mlx.prepare(pixels, squares)), host.prepare(_image(), squares))
    assert pixels.dtype == mx.uint8


@pytest.mark.mlx
def test_mlx_frame_rounds_like_numpy():
    pytest.importorskip("mlx.core")
    from fastforks.pose.models.gemx import mlx  # noqa: PLC0415 - needs MLX

    values = ((np.arange(-4, 1030, dtype=np.float32) / 2) / np.float32(255)).reshape(1, 1, 1, -1)
    batched = np.repeat(values, 3, 1)  # every half-way value, and some out of range
    np.testing.assert_array_equal(np.array(mlx.frame(batched)), host.frame(batched))
