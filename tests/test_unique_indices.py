"""Packed integer grouping must preserve the order and identity of distinct rows."""

import numpy as np
import pytest
import torch

from fastforks import retrieval
from fastforks.retrieval import _api
from fastforks.shared.ranking import top_k_stable
from fastforks.shared.unique_indices import unique_edges, voxel_groups


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("bound", [0, 1, 1 << 20, (1 << 20) + 1, 1 << 31])
def test_voxel_groups(device: str, bound: int) -> None:
    x = torch.randint(-10, 10, (3, 1024), device=device, dtype=torch.int32).t()
    if bound:
        x[0] = -bound
        x[1] = bound - 1
        x[2] = x[0]
        x[3] = 0
        x[4, 0] = 1
        x[4, 1:] = -bound
    else:
        x = x[:0]
    groups, expected = torch.unique(x, dim=0, return_inverse=True)
    count, inverse = voxel_groups(x)
    assert count == len(groups)
    assert torch.equal(inverse, expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("maximum", [0, 10, (1 << 31) - 1, 1 << 32, -7])
def test_unique_edges(device: str, maximum: int) -> None:
    a, b = torch.randint(0, 37, (2, 11, 101), device=device)
    if maximum:
        a[0, 0] = maximum
        b[0, 1] = maximum
    else:
        a, b = a[:0], b[:0]
    rows = torch.stack((a, b), dim=-1).reshape(-1, 2).sort(dim=1).values
    expected = torch.unique(rows, dim=0)
    assert torch.equal(unique_edges(a, b), expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_retrieval_pairs(device: str) -> None:
    desc = torch.randn(97, 128, device=device)
    for data in (desc, desc.cpu().numpy()):
        result = retrieval.pairs(data, k=17)
        j = torch.as_tensor(retrieval.top_k(data, None, 17)[1])
        i = torch.arange(len(j), device=j.device)[:, None].expand_as(j)
        expected = torch.stack((i, j), dim=-1).reshape(-1, 2).sort(dim=1).values
        assert torch.equal(torch.as_tensor(result), torch.unique(expected, dim=0))
        if isinstance(data, np.ndarray):
            assert isinstance(result, np.ndarray)
            assert result.dtype == np.int64


@pytest.mark.parametrize("k", [1, 7, 32, 127, 256])
def test_stable_retrieval(k: int, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(128)
    query = rng.integers(-2, 3, (29, 9)).astype(np.float32)
    query[0] = 0
    database = rng.integers(-2, 3, (256, 9)).astype(np.float32)
    database[::3] = database[0]
    monkeypatch.setattr(_api, "_CHUNK", 256 * 12)
    values, indices = retrieval.top_k(query, database, k)
    full = query @ database.T
    expected = np.argsort(-full, axis=1, kind="stable")[:, :k]
    np.testing.assert_array_equal(indices, expected)
    np.testing.assert_array_equal(values, np.take_along_axis(full, expected, 1))


def test_nonfinite_scores() -> None:
    scores = np.zeros((16, 256), dtype=np.float32)
    scores[1::2, ::2] = np.nan
    scores[0, :] = np.nan
    scores[1, ::3] = np.inf
    scores[2, ::4] = -np.inf
    np.testing.assert_array_equal(top_k_stable(scores, 20), np.argsort(-scores, axis=1, kind="stable")[:, :20])
