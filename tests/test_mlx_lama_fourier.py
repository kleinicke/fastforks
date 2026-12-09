"""The Fourier transforms of the MLX LaMa port against NumPy, by matrix products and by `mx.fft`."""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from fastforks.restoration.models.lama import mlx_net  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="MLX needs Metal")


H, W = mlx_net.DFT_MAX_H, mlx_net.DFT_MAX_W
# both sides powers of two, odd sides, tiny, the longest matrices, and above each bound: side or area (`mx.fft` runs)
SIZES = [(16, 32), (64, 64), (13, 22), (45, 31), (2, 2), (H, 6), (6, W), (H + 1, 6), (6, W + 1), (H, W)]


@pytest.mark.parametrize(("h", "w"), SIZES)
def test_transforms_match_numpy(h: int, w: int) -> None:
    """Forward and inverse agree with the orthonormal `numpy.fft`, arbitrary (non-Hermitian) bins included."""
    rng = np.random.default_rng(43)
    matrices = mlx_net._matrices(h, w)
    assert bool(matrices) == (h <= H and w <= W and h * w <= mlx_net.DFT_MAX_AREA)

    x = rng.standard_normal((1, h, w, 3)).astype(np.float32)
    want = np.fft.rfft2(x, axes=(1, 2), norm="ortho")
    got = np.array(mlx_net._forward(mx.array(x), matrices))
    np.testing.assert_allclose(got, np.stack([want.real, want.imag], -1), atol=1e-4)

    z = rng.standard_normal((1, h, w // 2 + 1, 3, 2)).astype(np.float32)
    want = np.fft.irfft2(z[..., 0] + 1j * z[..., 1], s=(h, w), axes=(1, 2), norm="ortho")
    got = np.array(mlx_net._inverse(mx.array(z), w, matrices))
    np.testing.assert_allclose(got, want, atol=1e-4)
