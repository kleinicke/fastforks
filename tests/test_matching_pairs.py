"""`MatchingModel.match_pairs` and its `PairCache`: results independent of the cache limit, Belady eviction."""

from __future__ import annotations

import dataclasses
import types

import numpy as np
import pytest
import torch
from PIL import Image

from fastforks import matching
from fastforks._core import registry
from fastforks._core.errors import InputError
from fastforks._core.image import decode_image
from fastforks._core.linux_graph_defaults import CachedMatch
from fastforks.matching import _api as matching_api
from fastforks.matching import _pairs
from fastforks.matching._pairs import PairCache, nbytes
from fastforks.matching._runner import FeatureMatcher, ImageGeometry, Runner
from fastforks.matching.models.lightglue.params import Params as SparseParams


def run(pairs: list[tuple[int, int]], limit: int, size: int = 10) -> tuple[PairCache, list[tuple[int, int]], int]:
    """The cache over `pairs` with results of `size` bytes: it, what every pair got, the most bytes after a pair."""
    cache = PairCache(pairs, limit, size=lambda _: size)
    got, peak = [], 0
    for pair in pairs:
        got.append((cache.get(pair[0], lambda i=pair[0]: i), cache.get(pair[1], lambda j=pair[1]: j)))
        cache.done(pair)
        peak = max(peak, cache.bytes)
        assert cache.bytes == size * len(cache.kept) <= max(limit, 0)
    assert not cache.kept  # every image is freed after its last pair
    return cache, got, peak


def lru_misses(pairs: list[tuple[int, int]], count: int) -> int:
    """Misses of a least-recently-used cache of `count` images."""
    kept: list[int] = []
    misses = 0
    for pair in pairs:
        for i in pair:
            misses += i not in kept
            kept = [*[k for k in kept if k != i], i][-count:]
    return misses


def test_pair_cache_frees_after_the_last_pair():
    """Sequential pairs need two descriptors at a time, whatever the limit allows."""
    pairs = [(i, i + 1) for i in range(50)]
    cache, got, peak = run(pairs, limit=1000)
    assert got == pairs
    assert (cache.misses, cache.hits) == (51, 49)  # every image once
    assert peak == 10  # after a pair only its second image has a later pair


@pytest.mark.parametrize("limit", [0, 10, 30, 100, 10**6])
def test_pair_cache_results_do_not_depend_on_the_limit(limit: int):
    gen = np.random.default_rng(0)
    pairs = [(int(a), int(b)) for a, b in gen.integers(0, 40, (300, 2))]
    cache, got, _ = run(pairs, limit)
    assert got == pairs
    assert cache.hits + cache.misses == 2 * len(pairs)
    if limit == 10**6:
        assert cache.misses == len({i for p in pairs for i in p})


def test_pair_cache_drops_the_furthest_next_use():
    """Belady: with room for two, image 0 (needed again at once) stays, 1 and 2 (needed late) go first."""
    pairs = [(0, 1), (0, 2), (0, 3), (0, 4), (3, 4), (1, 2)]
    cache, _, _ = run(pairs, limit=20)
    assert cache.misses == 7  # 0-4 once, 1 and 2 again; an LRU of two images recomputes more
    assert lru_misses(pairs, 2) > cache.misses
    gen = np.random.default_rng(1)  # retrieval-style: 200 images, 5 neighbours each
    pairs = [(i, int(j)) for i in range(200) for j in gen.integers(0, 200, 5)]
    assert run(pairs, limit=80)[0].misses < lru_misses(pairs, 8)


@dataclasses.dataclass(frozen=True)
class Params:
    coarse_size: int
    fine_size: int
    keep_descriptors: int = 0


class Dummy(Runner):
    """Warp = the pixel grid shifted by the two images' red means; the mean of an image is its per-image part."""

    Params = Params
    described = 0

    def __call__(self, image1, image2):
        return self.match(image1, image2, (image1.mean(), image2.mean()))

    def describe(self, image):
        Dummy.described += 1
        return image.mean()

    def match(self, image1, image2, described):  # noqa: ARG002 - test stub
        b, _, h, w = image1.shape
        ys, xs = torch.meshgrid(torch.arange(h) + described[0], torch.arange(w) + described[1], indexing="ij")
        return {"warp": torch.stack((xs, ys)).expand(b, 2, h, w), "certainty": torch.ones(b, h, w)}


@pytest.mark.parametrize("cache_mb", [0.0, 512.0])
def test_match_pairs_equals_single_calls(monkeypatch, cache_mb: float):
    monkeypatch.setattr(registry, "import_model", lambda _card: types.SimpleNamespace(RUNNERS={"portable": Dummy}))
    model = matching.load("romav2", device="cpu", mode="portable")
    images = [np.full((16 + i, 24, 3), 20 * i, np.uint8) for i in range(5)]
    pairs = [(0, 1), (1, 2), (0, 2), (3, 4), (2, 0), (4, 4)]
    Dummy.described = 0
    results = list(model.match_pairs(images, pairs, cache_mb=cache_mb))
    assert Dummy.described == (5 if cache_mb else 11)  # (4, 4): one image
    for (i, j), result in zip(pairs, results, strict=True):
        single = model(images[i], images[j])
        assert torch.equal(result.warp, single.warp)
        assert torch.equal(result.certainty, single.certainty)
        assert result.warp.shape == (2, 16 + i, 24)


def test_nbytes_counts_dict_values():
    value = {"keypoints": torch.zeros(4, 2), "descriptors": [torch.zeros(4, 8)], "name": "x"}
    assert nbytes(value) == 4 * (8 + 32)


class SparseDummy(Runner):
    """Keypoints = the image corners scaled by its red mean; `match` does not read the images."""

    Params = SparseParams
    match_reads_images = False

    def __call__(self, image1, image2):
        return self.match(image1, image2, (self.describe(image1), self.describe(image2)))

    def describe(self, image):
        return {"keypoints": torch.tensor([[0.0, 0.0], [1.0, 1.0]]) * image[0, 0].mean() + image.shape[-1]}

    def match(self, image1, image2, described):  # noqa: ARG002 - test stub
        return {
            "keypoints1": described[0]["keypoints"],
            "keypoints2": described[1]["keypoints"],
            "pairs": torch.tensor([[0, 0], [1, 1]]),
            "scores": torch.ones(2),
        }


def test_match_pairs_admits_only_long_cached_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        registry, "import_model", lambda _card: types.SimpleNamespace(RUNNERS={"portable": SparseDummy})
    )
    model = matching.load("aliked-lightglue", device="cpu", mode="portable")
    marker = CachedMatch(1024, 15)
    monkeypatch.setattr(model._runner, "cached_graph_input", marker)
    calls = []
    session = model._session

    def record(*, graph_input: object = None):
        calls.append(graph_input)
        return session(graph_input=graph_input)

    monkeypatch.setattr(model, "_session", record)
    images = [np.full((64, 72, 3), 20 * i, np.uint8) for i in range(3)]
    n = marker.min_pairs
    pairs = [(0, 1)] * n + [(1, 2)] + [(0, 2)] * n + [(0, 1)]
    list(model.match_pairs(images, pairs))
    assert calls == [None] * (n + 1) + [marker] * (n + 1)
    calls.clear()
    list(model.match_pairs(images, pairs, cache_mb=0))
    assert calls == [None] * len(pairs)


@pytest.mark.parametrize(
    ("runner", "decoded_mb", "once"), [(Dummy, 1024.0, True), (Dummy, 0.0, False), (SparseDummy, 0.0, True)]
)
def test_match_pairs_decodes_files_once(monkeypatch, tmp_path, runner, decoded_mb: float, *, once: bool):
    """Files are decoded ahead and kept while later pairs need them (within `DECODED_MB`); a runner whose `match`
    does not read the images needs no file again once its `describe` result is kept."""
    card = "romav2" if runner is Dummy else "aliked-lightglue"
    monkeypatch.setattr(registry, "import_model", lambda _card: types.SimpleNamespace(RUNNERS={"portable": runner}))
    monkeypatch.setattr(matching_api, "DECODED_MB", decoded_mb)
    model = matching.load(card, device="cpu", mode="portable")
    arrays = [np.full((64 + i, 72, 3), 20 * i, np.uint8) for i in range(5)]
    paths = [tmp_path / f"{i}.png" for i in range(5)]
    for path, array in zip(paths, arrays, strict=True):
        Image.fromarray(array).save(path)
    calls = []
    monkeypatch.setattr(_pairs, "decode_image", lambda p: calls.append(p) or decode_image(p))
    pairs = [(0, 1), (1, 2), (0, 2), (3, 4), (2, 0), (4, 4), (0, 3)]
    results = list(model.match_pairs(paths, pairs))
    assert (len(calls) == len(paths)) == once
    for result, expected in zip(results, model.match_pairs(arrays, pairs), strict=True):
        for name in ("keypoints1", "keypoints2") if model.sparse else ("warp",):
            assert torch.equal(getattr(result, name), getattr(expected, name))


@pytest.mark.parametrize("streams", [2, 3])
def test_match_pairs_at_once_equals_one_at_a_time(monkeypatch, streams: int):
    """`Runner.match_streams` pairs at a time (CUDA streams; plain threads here): the same results in pair order."""
    monkeypatch.setattr(
        registry, "import_model", lambda _card: types.SimpleNamespace(RUNNERS={"portable": SparseDummy})
    )
    model = matching.load("aliked-lightglue", device="cpu", mode="portable")
    images = [np.full((64 + i, 72, 3), 20 * i, np.uint8) for i in range(5)]
    pairs = [(0, 1), (1, 2), (0, 2), (3, 4), (2, 0), (4, 4), (0, 3)]
    expected = list(model.match_pairs(images, pairs, cache_mb=0.0))
    monkeypatch.setattr(matching_api, "_match_streams", lambda _model, *, lazy: streams if lazy else 1)
    for cache_mb in (0.0, 512.0):
        results = list(model.match_pairs(images, pairs, cache_mb=cache_mb))
        assert len(results) == len(pairs)
        for result, want in zip(results, expected, strict=True):
            assert torch.equal(result.keypoints1, want.keypoints1)
            assert torch.equal(result.keypoints2, want.keypoints2)
            assert torch.equal(result.pairs, want.pairs)


class ManyDummy(SparseDummy):
    """`SparseDummy` with `match_many`: the window's pairs in one call (each result marks the call's size)."""

    matches_many = True
    calls: list[int] = []  # noqa: RUF012 - test counter

    def match_many(self, described):
        ManyDummy.calls.append(len(described))
        return [self.match(None, None, d) for d in described]


def test_match_pairs_uses_match_many_per_window(monkeypatch):
    """A runner with `match_many` gets `_AT_ONCE_WINDOW` pairs per call; results in pair order, as single calls."""
    monkeypatch.setattr(registry, "import_model", lambda _card: types.SimpleNamespace(RUNNERS={"portable": ManyDummy}))
    monkeypatch.setattr(matching_api, "_AT_ONCE_WINDOW", 3)
    model = matching.load("aliked-lightglue", device="cpu", mode="portable")
    images = [np.full((64 + i, 72, 3), 20 * i, np.uint8) for i in range(5)]
    pairs = [(0, 1), (1, 2), (0, 2), (3, 4), (2, 0), (4, 4), (0, 3)]
    ManyDummy.calls.clear()
    results = list(model.match_pairs(images, pairs))
    assert ManyDummy.calls == [3, 3, 1]
    for (i, j), result in zip(pairs, results, strict=True):
        single = model(images[i], images[j])
        assert torch.equal(result.keypoints1, single.keypoints1)
        assert torch.equal(result.keypoints2, single.keypoints2)
        assert torch.equal(result.pairs, single.pairs)


def test_match_pairs_rejects_bad_indices(monkeypatch):
    monkeypatch.setattr(registry, "import_model", lambda _card: types.SimpleNamespace(RUNNERS={"portable": Dummy}))
    model = matching.load("romav2", device="cpu", mode="portable")
    images = [np.zeros((16, 24, 3), np.uint8)] * 2
    with pytest.raises(InputError, match=r"pair \(0, 5\) indexes outside the 2 images"):
        list(model.match_pairs(images, [(0, 5)]))
    with pytest.raises(InputError, match="indexes outside"):
        list(model.match_pairs(images, [(-1, 0)]))


def test_nbytes_counts_numpy_arrays():
    value = {"a": np.zeros((2, 4), np.float32), "b": [np.zeros(3, np.uint8)]}
    assert nbytes(value) == 32 + 3


def test_match_from_cached_geometry(monkeypatch):
    class GeometryMatcher(FeatureMatcher):
        Params = SparseParams

        def __init__(self, ctx):
            super().__init__(ctx)
            self.net = types.SimpleNamespace(describe=lambda image: image.mean(), match=self._pair)

        @staticmethod
        def _pair(a, b, f, g):
            assert isinstance(a, ImageGeometry)
            assert isinstance(b, ImageGeometry)
            assert a.dtype == b.dtype == torch.float32
            assert a.device == b.device == torch.device("cpu")
            return {
                "keypoints1": f.new_tensor([[a.shape[-1] - 1, a.shape[-2] - 1]]),
                "keypoints2": g.new_tensor([[b.shape[-1] - 1, b.shape[-2] - 1]]),
                "pairs": torch.tensor([[0, 0]]),
                "scores": torch.ones(1),
            }

        def __call__(self, image1, image2):
            return self.match(image1, image2, (self.describe(image1), self.describe(image2)))

    monkeypatch.setattr(
        registry, "import_model", lambda _card: types.SimpleNamespace(RUNNERS={"portable": GeometryMatcher})
    )
    model = matching.load("aliked-lightglue", device="cpu", mode="portable")
    images = [np.zeros((64 + i, 80 + i, 3), np.uint8) for i in range(3)]
    pairs = [(0, 1), (1, 2), (2, 0), (0, 1)]
    checked = model._checked
    reads = []

    def track(image):
        reads.append(image.shape)
        return checked(image)

    monkeypatch.setattr(model, "_checked", track)
    results = list(model.match_pairs(images, pairs))
    assert len(reads) == len(images)
    for (i, j), out in zip(pairs, results, strict=True):
        assert out.keypoints1.tolist() == [[79 + i, 63 + i]]
        assert out.keypoints2.tolist() == [[79 + j, 63 + j]]


def test_extra_stages_share_one_budget_and_expire_on_last_use() -> None:
    cache = PairCache([(0, 1), (0, 2), (2, 1)], 40)
    for i in (0, 1):
        cache.get(i, lambda: torch.zeros(1))
    value = cache.stage(0, 16, lambda: torch.ones(8))
    assert cache.bytes == 40
    cache.stage(1, 16, lambda: torch.ones(8))
    assert cache.bytes == 40
    cache.done((0, 1))
    assert cache.stage(0, 16, lambda: torch.zeros(8)) is value
    assert cache.bytes == 8
    cache.get(2, lambda: torch.zeros(1))
    cache.stage(2, 16, lambda: torch.ones(7))
    assert cache.bytes == 40
    cache.done((0, 2))
    cache.done((2, 1))
    assert cache.bytes == 0


def test_descriptors_displace_stages_but_never_the_reverse() -> None:
    cache = PairCache([(0, 1), (1, 2), (0, 1)], 40)
    for i in (0, 1):
        cache.get(i, lambda: torch.zeros(1))
    cache.stage(0, 32, lambda: torch.ones(8))
    cache.done((0, 1))
    cache.get(2, lambda: torch.zeros(1))
    assert cache.bytes == 12
    assert set(cache.kept) == {0, 1, 2}
    assert not cache.stage(0, 32, lambda: torch.zeros(8)).any()
    cache.done((1, 2))
    cache.done((0, 1))
    assert cache.bytes == 0


def test_stages_prefer_earlier_reuse() -> None:
    pairs = [(0, 1), (2, 3), (2, 3), (1, 0)]
    cache = PairCache(pairs, 40)
    for i in (0, 1):
        cache.get(i, lambda: torch.zeros(1))
    cache.stage(0, 32, lambda: torch.zeros(6))
    cache.done(pairs[0])
    for i in (2, 3):
        cache.get(i, lambda: torch.zeros(1))
    selected = cache.stage(2, 32, lambda: torch.ones(6))
    cache.done(pairs[1])
    assert cache.bytes == 40
    assert cache.stage(2, 32, lambda: torch.zeros(6)) is selected
    cache.done(pairs[2])
    cache.done(pairs[3])
    assert cache.bytes == 0
