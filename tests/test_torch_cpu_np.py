"""`shared/torch_cpu_np.py`: PyTorch's CPU resize / pool kernels in NumPy equal torch's results bit for bit."""

from __future__ import annotations

import platform
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn.functional as tf

from fastforks.shared import torch_cpu_np as ops

F = np.float32
# The sums reproduce torch's 128-bit (NEON) kernels; x86 torch builds (AVX2/AVX-512) add in another order, so the
# last bits differ there: bit-exact on arm, a few float32 ulps (rtol 1e-6) elsewhere.
_ARM = platform.machine().lower() in {"arm64", "aarch64"}

# Torch 2.10 to 2.15 round the bilinear source index as `ops` does; older and newer ones differ in a weight's last bits.
_SAME_WEIGHTS = (2, 10) <= tuple(map(int, torch.__version__.split(".")[:2])) < (2, 16)


def _assert_torch_equal(got: np.ndarray, want: np.ndarray) -> None:
    if _ARM:
        np.testing.assert_array_equal(got, want)
    else:
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=0)


def _round32(q: Fraction) -> np.float32:
    """The float32 nearest to the exact `q` (ties to even)."""
    if q == 0:
        return F(0)
    e = abs(q).numerator.bit_length() - abs(q).denominator.bit_length()
    while Fraction(2) ** e > abs(q):
        e -= 1
    while Fraction(2) ** (e + 1) <= abs(q):
        e += 1
    ulp = Fraction(2) ** (e - 23)
    return F(float(round(q / ulp) * ulp))


def test_fma32_rounds_once() -> None:
    rng = np.random.default_rng(0)
    a, b = (rng.standard_normal(3000).astype(F) for _ in range(2))
    c = (rng.standard_normal(3000) * 1e-3).astype(F)
    # near ties: c is half an ulp of the float32 nearest to a * b (the product's own residue decides)
    p = (a.astype(np.float64) * b).astype(F)
    c[:1000] = np.spacing(p[:1000]) / 2 * np.where(rng.random(1000) < 0.5, 1, -1)
    # exact ties: factors of 12 bits make the product exact, c is half an ulp of it
    a[1000:2000] = (a[1000:2000].view(np.int32) & ~np.int32(0xFFF)).view(F)
    b[1000:2000] = (b[1000:2000].view(np.int32) & ~np.int32(0xFFF)).view(F)
    q = a[1000:2000] * b[1000:2000]
    c[1000:2000] = np.spacing(q) / 2 * np.where(rng.random(1000) < 0.5, 1, -1)
    got = ops.fma32(a, b, c)
    want = np.array(
        [
            _round32(Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z)))
            for x, y, z in zip(a, b, c, strict=True)
        ],
        F,
    )
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("seed", range(3))
def test_area_resize_equals_torch(seed: int) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(60):
        h, w = (int(v) for v in rng.integers(2, 130, 2))
        size = tuple(int(v) for v in rng.integers(1, 20, 2))
        big = rng.random((3, h + 5, w + 7), dtype=F) * F(255)
        patch = big[:, 2 : 2 + h, 3 : 3 + w]  # a strided view, as a face crop of a frame
        want = tf.interpolate(torch.from_numpy(big)[:, 2 : 2 + h, 3 : 3 + w][None], size=size, mode="area")[0].numpy()
        _assert_torch_equal(ops.area_resize(patch, size), want)


@pytest.mark.parametrize(
    ("h", "w"), [(1, 1), (1, 9), (9, 1), (5, 7), (30, 70), (300, 300), (1000, 3), (3, 1000), (700, 900)]
)
@pytest.mark.parametrize("full_width", [False, True])
def test_area_mean_equals_torch(h: int, w: int, *, full_width: bool) -> None:
    """A `(1, 1)` output is a mean over `(H, W)`, summed in torch's reduction order (rows coalesce for full width)."""
    rng = np.random.default_rng(h * 1009 + w)
    for _ in range(3):
        big = rng.random((3, h + 4, w + (0 if full_width else 6)), dtype=F) * F(255)
        cols = slice(None) if full_width else slice(2, 2 + w)
        want = tf.interpolate(torch.from_numpy(big)[:, 1 : 1 + h, cols][None], size=(1, 1), mode="area")[0].numpy()
        _assert_torch_equal(ops.area_resize(big[:, 1 : 1 + h, cols], (1, 1)), want)


def test_area_resize_of_a_batch() -> None:
    rng = np.random.default_rng(5)
    x = rng.random((4, 3, 200, 310), dtype=F)
    want = tf.interpolate(torch.from_numpy(x), size=(48, 75), mode="area").numpy()
    _assert_torch_equal(ops.area_resize(x, (48, 75)), want)


@pytest.mark.parametrize("channels", [1, 2, 3, 4, 5, 8])
def test_bilinear_resize_equals_torch(channels: int) -> None:
    rng = np.random.default_rng(channels)
    for _ in range(80):
        h, w = (int(v) for v in rng.integers(1, 300, 2))
        if rng.random() < 0.5:  # around the kernel switch at H + W = 128
            h = int(rng.integers(1, 127))
            w = int(rng.integers(max(1, 124 - h), 134 - h))
        oh, ow = (int(v) for v in rng.integers(1, 25, 2))
        small = rng.random((channels, oh, ow), dtype=F) * F(255)
        want = tf.interpolate(torch.from_numpy(small)[None], size=(h, w), mode="bilinear", align_corners=False)[0]
        if not _SAME_WEIGHTS:  # up to ~3e-4 off on 0..255
            np.testing.assert_allclose(ops.bilinear_resize(small, (h, w)), want.numpy(), rtol=0, atol=1e-3)
        else:
            _assert_torch_equal(ops.bilinear_resize(small, (h, w)), want.numpy())


def test_nearest_resize_equals_torch() -> None:
    rng = np.random.default_rng(3)
    for _ in range(200):
        oh, ow = (int(v) for v in rng.integers(1, 20, 2))
        h, w = (int(v) for v in rng.integers(1, 400, 2))
        small = rng.random((3, oh, ow), dtype=F)
        want = tf.interpolate(torch.from_numpy(small)[None], size=(h, w), mode="nearest")[0].numpy()
        np.testing.assert_array_equal(ops.nearest_resize(small, (h, w)), want)


def test_dilate_equals_max_pool() -> None:
    rng = np.random.default_rng(4)
    for r in (1, 2, 5, 17):
        m = (rng.random((40, 61)) > 0.9).astype(F)
        want = tf.max_pool2d(torch.from_numpy(m)[None, None], 2 * r + 1, stride=1, padding=r)[0, 0].numpy()
        np.testing.assert_array_equal(ops.dilate(m, r), want)


@pytest.mark.skipif(not _SAME_WEIGHTS, reason="this torch rounds its bilinear source index another way")
@pytest.mark.parametrize("align_corners", [False, True])
def test_linear_matrix_holds_torchs_bilinear_weights(*, align_corners: bool) -> None:
    """Every entry is torch's bilinear weight bit for bit (the copies it replaced were off by an ulp)."""
    for n_in in (1, 2, 3, 13, 37, 97, 255, 518, 1080):
        for n_out in (1, 3, 14, 64, 224, 480, 994, 1920):
            eye = torch.eye(n_in).view(n_in, 1, n_in, 1)
            want = tf.interpolate(eye, size=(n_out, 1), mode="bilinear", align_corners=align_corners)
            got = ops.linear_matrix(n_in, n_out, align_corners=align_corners)
            np.testing.assert_array_equal(got, want.view(n_in, n_out).T.numpy(), err_msg=f"{n_in} -> {n_out}")
