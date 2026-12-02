"""`graph_mlx` resizes of inputs of a few values, which MLX binds as `constant` (no `device` pointer into them)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

from fastforks.kernels.graph_mlx import ops  # noqa: E402

pytestmark = pytest.mark.mlx


def _want(x: np.ndarray, size: tuple[int, ...], mode: str) -> np.ndarray:
    return torch.nn.functional.interpolate(torch.from_numpy(x), size, mode=mode, align_corners=False).numpy()


@pytest.mark.parametrize("src", [(1, 1), (1, 2)])
def test_bilinear_of_a_tiny_map(src: tuple[int, int]) -> None:
    x = np.random.default_rng(0).random((1, 3, *src), dtype=np.float32)
    ratios = (src[0] / 8, src[1] / 12)
    want = _want(x, (8, 12), "bilinear")
    got = ops.bilinear(mx.array(x), (8, 12), ratios, align=False)
    np.testing.assert_allclose(np.asarray(got), want, atol=1e-6)
    nhwc = ops.bilinear_nhwc(mx.array(x.transpose(0, 2, 3, 1)), (8, 12), ratios, align=False)
    np.testing.assert_allclose(np.asarray(nhwc).transpose(0, 3, 1, 2), want, atol=1e-6)


def test_trilinear_of_a_tiny_volume() -> None:
    x = np.random.default_rng(1).random((1, 1, 1, 1, 2), dtype=np.float32)
    got = ops.trilinear(mx.array(x), (4, 4, 8), (1 / 4, 1 / 4, 2 / 8), align=False)
    np.testing.assert_allclose(np.asarray(got), _want(x, (4, 4, 8), "trilinear"), atol=1e-6)


@pytest.mark.parametrize("skip", ["nhwc", "projected"])
def test_up2_skip_of_a_tiny_map(skip: str) -> None:
    x = np.array([-1.0, 2.0], np.float32).reshape(1, 1, 1, 2)
    want = np.maximum(_want(x, (2, 4), "bilinear"), 0.0).transpose(0, 2, 3, 1)
    if skip == "projected":
        got = ops.up2_skip(
            mx.array(x.transpose(0, 2, 3, 1)), mx.zeros((1, 2, 2, 4)), mx.ones((1, 2)), mx.zeros((1,)), relu=True
        )
    else:
        got = ops.up2_skip(mx.array(x.transpose(0, 2, 3, 1)), mx.zeros((1, 2, 4, 1)), relu=True)
    np.testing.assert_allclose(np.asarray(got), want, atol=1e-6)
