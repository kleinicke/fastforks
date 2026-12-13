"""Overlapping groups retain only independent per-image features, with fixed encoder batch shapes."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from fastforks._core.errors import InputError
from fastforks.multiview._api import MultiViewModel
from fastforks.multiview._groups import _ViewCache


class _Encoder:
    """Expose the input index, an encoder-width fingerprint and an order-dependent scene result."""

    min_views = 2
    max_views = 8

    def __init__(self) -> None:
        self.batches = []

    @staticmethod
    def resize(x):
        return x, *x.shape[-2:]

    def encode_views(self, x):
        assert x.ndim == 5
        assert x.shape[0] == 1
        self.batches.append(x.shape[1])
        return x[0, :, :1] + x.shape[1] * 100

    def encoded_scene(self, x, *, encode):
        tokens = encode(x[None])
        return tokens.sub_(tokens[0].clone() * 2)


class _Model:
    reconstruct_groups = MultiViewModel.reconstruct_groups
    variant = SimpleNamespace(ref="test@1")

    def __init__(self):
        self._runner = _Encoder()

    @staticmethod
    def _images(views):
        return torch.stack(views)

    def _predict_views(self, predict, views):
        return predict(self._images(views))

    def __call__(self, views):
        return self._runner.encoded_scene(self._images(views), encode=self._runner.encode_views)


def _images(n):
    return torch.arange(n).float().view(n, 1, 1, 1).expand(n, 3, 3, 4)


def test_reordered_groups_and_batch_width() -> None:
    model = _Model()
    images = _images(6)
    groups = [(0, 1, 2), (3, 4, 5), (1, 0, 4), (5, 5, 3), (0, 1), (1, 0)]
    expected = list(model.reconstruct_groups(images, groups, cache_mb=0))
    model._runner.batches.clear()
    actual = list(model.reconstruct_groups(images, groups))
    assert model._runner.batches == [3, 3, 2]
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)


def test_partial_hits_fill_the_next_group() -> None:
    model = _Model()
    groups = [(0, 1, 2), (1, 2, 3), (2, 3, 4), (4, 3, 2)]
    images = _images(5)
    results = list(model.reconstruct_groups(images, groups))
    assert model._runner.batches == [3, 3]
    assert all(torch.equal(r, model([images[i] for i in g])) for g, r in zip(groups, results, strict=True))


@pytest.mark.parametrize("budget", [0, 47, 48, 96, 144, 480])
def test_bounded_storage_and_eviction(budget: int) -> None:
    rng = random.Random(115)  # noqa: S311 - deterministic test inputs
    images = _images(10)
    groups = [tuple(rng.choices(range(len(images)), k=3)) for _ in range(75)]
    encoder = _Encoder()
    cache = _ViewCache(groups, budget, encoder.encode_views, lambda ids: images[ids])
    for pos, group in enumerate(groups):
        x = images[list(group)][None]
        out = cache.tokens(pos, x)
        assert torch.equal(out, x[0, :, :1] + 300)
        out.zero_()
        assert sum(t.untyped_storage().nbytes() for t in cache.kept.values()) <= budget
    assert not cache.kept
    assert set(encoder.batches) == {3}


@pytest.mark.parametrize("kind", ["staged", "_ff_eager"])
def test_streamed_or_compiled_runs_keep_their_own_forward(kind: str) -> None:
    model = _Model()
    setattr(model._runner, kind, object())
    list(model.reconstruct_groups(_images(2), [(0, 1), (1, 0)]))
    assert model._runner.batches == [2, 2]


@pytest.mark.parametrize("group", [(0,), (-1, 1), (0, 2), (True, 0), (0, 1.0)])
def test_bad_indices_or_group_sizes(group):
    with pytest.raises(InputError):
        list(_Model().reconstruct_groups(_images(2), [group]))


@pytest.mark.parametrize("value", [-1.0, float("inf"), float("nan"), True])
def test_invalid_cache_budget(value):
    with pytest.raises(InputError, match="cache_mb"):
        list(_Model().reconstruct_groups(_images(2), [(0, 1)], cache_mb=value))


def test_sliding_groups_pack_new_views_into_full_batches() -> None:
    model = _Model()
    groups = [tuple(range(i, i + 4)) for i in range(9)]
    result = list(model.reconstruct_groups(_images(12), groups))
    assert len(result) == len(groups)
    assert model._runner.batches == [4, 4, 4]
    for i, out in enumerate(result):
        assert out[:, 0, 0, 0].tolist() == [j - 400 - i for j in range(4)]
