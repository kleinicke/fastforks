"""`volume._host` (NumPy) against its PyTorch twins: the same bits on random data."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest
import torch

from fastforks.volume import _host
from fastforks.volume._nnunet import _bbox, _normalise, _pad, gaussian
from fastforks.volume._plan import Norm
from fastforks.volume.models.totalsegmentator.model import zoom_linear, zoom_nearest


@pytest.mark.skipif(sys.version_info < (3, 13), reason="math.fma needs Python 3.13")
def test_fma():
    rng = np.random.default_rng(0)
    a, b, c = (rng.standard_normal(2000) * 10.0 ** rng.integers(-3, 4, 2000) for _ in range(3))
    got = _host.fma(a, b, c)
    want = np.array([math.fma(x, y, z) for x, y, z in zip(a, b, c, strict=True)])
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("patch", [(16, 24, 20), (32, 32, 32), (8, 40, 9)])
def test_gaussian(patch):
    want = gaussian(patch, torch.device("cpu")).numpy()
    got = _host.gaussian(patch)
    assert got.dtype == want.dtype == np.float16
    np.testing.assert_array_equal(got, want)


def test_nonzero_box():
    rng = np.random.default_rng(1)
    x = np.zeros((2, 12, 14, 16), np.float32)
    x[0, 3:9, 2:11, 5:13] = rng.standard_normal((6, 9, 8))
    x[1, 4, 1, 14] = 1.0
    nz = torch.from_numpy(x != 0).any(0)
    assert _host.nonzero_box(x) == _bbox(nz)
    assert _host.nonzero_box(np.zeros_like(x)) == tuple(slice(0, n) for n in x.shape[1:])


def test_ct_normalise():
    rng = np.random.default_rng(2)
    x = (rng.standard_normal((2, 10, 12, 14)) * 800).astype(np.float32)
    norms = [Norm("CTNormalization", mean=90.5, std=140.25, lower=-900.0, upper=700.0)] * 2
    want = _normalise(torch.from_numpy(x), norms, None).numpy()
    np.testing.assert_array_equal(_host.ct_normalise(x, norms), want)
    with pytest.raises(Exception, match="no host implementation"):
        _host.ct_normalise(x, [Norm("ZScoreNormalization")] * 2)


@pytest.mark.parametrize("shape", [(5, 7, 9), (16, 16, 16), (4, 20, 3)])
def test_pad(shape):
    x = np.random.default_rng(3).standard_normal((1, *shape)).astype(np.float32)
    patch = (8, 16, 6)
    got, keep = _host.pad(x, patch)
    want, wkeep = _pad(torch.from_numpy(x), patch)
    np.testing.assert_array_equal(got, want.numpy())
    assert keep == wkeep


@pytest.mark.parametrize(
    ("src", "dst"), [((9, 11, 13), (14, 8, 21)), ((6, 6, 6), (13, 17, 9)), ((20, 5, 7), (7, 5, 30))]
)
def test_zoom_linear(src, dst):
    x = (np.random.default_rng(4).standard_normal(src) * 600).astype(np.float32)
    np.testing.assert_array_equal(_host.zoom_linear(x, dst), zoom_linear(torch.from_numpy(x), dst).numpy())


@pytest.mark.parametrize(
    ("src", "dst"), [((9, 11, 13), (14, 8, 21)), ((6, 6, 6), (13, 17, 9)), ((20, 5, 7), (7, 5, 30))]
)
def test_zoom_nearest(src, dst):
    x = np.random.default_rng(5).integers(0, 100, src).astype(np.uint8)
    np.testing.assert_array_equal(_host.zoom_nearest(x, dst), zoom_nearest(torch.from_numpy(x), dst).numpy())
