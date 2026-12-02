"""`tracking.smooth_path` and `tracking.OneEuroFilter` against numpy references."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from fastforks._core.errors import InputError
from fastforks.tracking import OneEuroFilter, smooth_path


def numpy_smooth(x: np.ndarray, sigma: float, w: np.ndarray) -> np.ndarray:
    """Reference: per frame a weighted least-squares line, Gaussian weights of the frame distance cut at 3 sigma."""
    t = len(x)
    out = np.empty_like(x)
    for i in range(t):
        j = np.arange(t)
        k = np.exp(-0.5 * ((j - i) / sigma) ** 2) * (np.abs(j - i) <= math.ceil(3 * sigma)) * w
        a = np.stack((np.ones(t), j - i), 1) * np.sqrt(k)[:, None]
        out[i] = np.linalg.lstsq(a, x * np.sqrt(k)[:, None], rcond=None)[0][0]
    return out


def test_smooth_path_matches_numpy_with_gaps() -> None:
    gen = np.random.default_rng(0)
    x = np.cumsum(gen.normal(size=(60, 3)), 0)
    w = np.ones(60)
    w[20:25] = 0
    got = smooth_path(torch.from_numpy(x), 2.5, mask=torch.from_numpy(w > 0))
    np.testing.assert_allclose(got.numpy(), numpy_smooth(x, 2.5, w), atol=1e-10)
    assert got.dtype == torch.float64


def test_smooth_path_matches_numpy_at_the_ends() -> None:
    gen = np.random.default_rng(2)
    x = np.cumsum(gen.normal(size=(30, 2)), 0)
    np.testing.assert_allclose(smooth_path(torch.from_numpy(x), 6.0).numpy(), numpy_smooth(x, 6.0, np.ones(30)))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_smooth_path_keeps_lines_and_shapes(dtype: torch.dtype) -> None:
    line = torch.arange(50.0)[:, None, None] * torch.tensor([1.0, -2.0]) + torch.zeros(1, 4, 1) + 1000  # [T, Q, 2]
    line = line.to(dtype)
    out = smooth_path(line, 4.0)
    assert out.shape == (50, 4, 2)
    assert out.dtype == dtype
    # a steady motion stays on its line up to the first and last frame and across gaps (no lag at the ends)
    torch.testing.assert_close(out, line, rtol=0, atol=1e-3)
    mask = torch.ones(50, dtype=torch.bool)
    mask[:5] = mask[20:26] = mask[-3:] = False
    torch.testing.assert_close(smooth_path(line, 4.0, mask=mask), line, rtol=0, atol=1e-3)
    # one valid sample within reach: its value; none: NaN
    lone = torch.zeros(40, dtype=dtype)
    lone[0] = 5.0
    got = smooth_path(lone, 2.0, mask=torch.arange(40) == 0)
    assert (got[:7] == 5).all()
    assert got[7:].isnan().all()
    nan = line.clone()
    nan[10] = float("nan")
    assert torch.isfinite(smooth_path(nan, 1.0)).all()
    assert smooth_path(torch.zeros(1, 2), 3.0).shape == (1, 2)


def test_smooth_path_errors() -> None:
    with pytest.raises(InputError, match="sigma"):
        smooth_path(torch.zeros(5), 0)
    with pytest.raises(InputError, match="mask"):
        smooth_path(torch.zeros(5, 2), 1.0, mask=torch.ones(4, dtype=torch.bool))


def numpy_one_euro(xs: np.ndarray, rate: float, min_cutoff: float, beta: float, d_cutoff: float) -> np.ndarray:
    """Reference: the paper's pseudo code (Casiez et al. 2012, fig. 2)."""

    def alpha(cutoff: np.ndarray | float) -> np.ndarray | float:
        return 1 / (1 + rate / (2 * np.pi * cutoff))

    out, x_hat, dx_hat = [xs[0]], xs[0], np.zeros_like(xs[0])
    for x in xs[1:]:
        dx_hat = dx_hat + alpha(d_cutoff) * ((x - x_hat) * rate - dx_hat)
        x_hat = x_hat + alpha(min_cutoff + beta * np.abs(dx_hat)) * (x - x_hat)
        out.append(x_hat)
    return np.array(out)


def test_one_euro_matches_the_paper() -> None:
    gen = np.random.default_rng(1)
    t = np.arange(200) / 60
    xs = np.stack([np.sin(2 * t), np.cos(5 * t)], 1) + gen.normal(scale=0.05, size=(200, 2))
    f = OneEuroFilter(rate=60.0, min_cutoff=1.5, beta=0.3)
    got = np.array([f(torch.from_numpy(x)).numpy() for x in xs])
    np.testing.assert_allclose(got, numpy_one_euro(xs, 60.0, 1.5, 0.3, 1.0), atol=1e-12)
    assert np.diff(got, 2, axis=0).std() < 0.5 * np.diff(xs, 2, axis=0).std()  # less jitter


def test_one_euro_timestamps_reset_and_errors() -> None:
    f = OneEuroFilter(rate=10.0)
    a = [float(f(torch.tensor([v]))) for v in (0.0, 1.0, 1.0)]
    f.reset()
    b = [float(f(torch.tensor([v]), timestamp=s)) for v, s in ((0.0, 0.0), (1.0, 0.1), (1.0, 0.2))]
    assert a == pytest.approx(b)
    with pytest.raises(InputError, match="increase"):
        f(torch.tensor([1.0]), timestamp=0.2)
    with pytest.raises(InputError, match="shape"):
        f(torch.zeros(2))
    with pytest.raises(InputError, match="min_cutoff"):
        OneEuroFilter(min_cutoff=0)
