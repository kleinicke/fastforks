"""`PairCache`: the per-image stage of a matcher (`Runner.describe`) over a known list of image pairs.

`DecodedImages`: the image files of such a list, decoded once in background threads ahead of their pairs.
"""

from __future__ import annotations

import copy
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from fastforks._core.image import _FILE, decode_image
from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import torch

    from fastforks._core.compat import Self
    from fastforks._core.image import ImageLike
else:
    torch = lazy("torch")


_T = TypeVar("_T")


def nbytes(value: object) -> int:
    """Bytes of the arrays in `value` (a torch / NumPy / MLX array, or lists / tuples / dict values of them)."""
    size = getattr(value, "nbytes", None)  # torch, NumPy and MLX arrays: no torch import for the others
    if isinstance(size, int):
        return size
    if isinstance(value, dict):
        value = list(value.values())
    return sum(nbytes(v) for v in value) if isinstance(value, (list, tuple)) else 0


def with_features(net: _T, features: Callable[..., Any]) -> _T:
    """Bind a feature reader to one invocation, leaving the shared network and its weights untouched."""
    local = copy.copy(net)
    local.features = features  # ty: ignore[unresolved-attribute] - the two matchers expose different signatures
    return local


class PairCache:
    """Keeps per-image results while later pairs need them, within `limit` bytes.

    The whole pair list is known, so the image whose next pair is furthest away is dropped first (Belady's rule: the
    fewest recomputations any cache of this size can reach) and an image is freed after its last pair. A dropped
    image is computed again when its next pair comes: the limit changes the time, never the results.
    """

    def __init__(self, pairs: Sequence[tuple[int, int]], limit: int, size: Callable[[Any], int] = nbytes) -> None:
        """`pairs`: image indices in the order `done` is called; `size`: the bytes of a result."""
        self.limit, self.size = limit, size
        self.uses: dict[int, list[int]] = {}  # image -> positions of its remaining pairs, the next one last
        for position in range(len(pairs) - 1, -1, -1):
            for image in set(pairs[position]):
                self.uses.setdefault(image, []).append(position)
        self.kept: dict[int, Any] = {}
        # Optional per-image stages share the descriptor budget. A new
        # descriptor can always reclaim their space, never the reverse.
        self._stages: dict[tuple[int, int], Any] = {}
        self._stage_bytes = 0
        self.bytes = self.hits = self.misses = 0

    def get(self, image: int, compute: Callable[[], Any]) -> Any:  # noqa: ANN401 - whatever `compute` returns
        """The kept result of `image`, or `compute()` (kept at least until `done`)."""
        if image in self.kept:
            self.hits += 1
            return self.kept[image]
        self.misses += 1
        value = self.kept[image] = compute()
        self.bytes += self.size(value)
        while self._stages and self.bytes > self.limit:
            self._discard(max(self._stages, key=lambda key: self.uses[key[0]][-1]))
        return value

    def _discard(self, key: tuple[int, int]) -> None:
        size = self.size(self._stages.pop(key))
        self.bytes -= size
        self._stage_bytes -= size

    def stage(self, image: int, level: int, compute: Callable[[], _T]) -> _T:
        """Reuse an immutable feature pyramid or other per-image stage until the next use.

        Keep descriptors first. When space is tight, prefer an imminent reuse over retaining
        features for a distant pair. Stages in use by the current pair have first priority.
        """
        key = image, level
        uses = self.uses[image]
        if key in self._stages:
            value = self._stages[key]
            if len(uses) == 1:  # release a final hit before the next image needs space
                self._discard(key)
            return value
        value = compute()
        if len(uses) < 2:  # noqa: PLR2004 - no use beyond the current pair
            return value
        size = self.size(value)
        needed = self.bytes + size - self.limit
        if needed > self._stage_bytes:
            return value
        if needed > 0:
            later = [k for k in self._stages if self.uses[k[0]][-1] > uses[-2]]
            if sum(self.size(self._stages[k]) for k in later) < needed:
                return value
            for other in sorted(later, key=lambda k: self.uses[k[0]][-1], reverse=True):
                self._discard(other)
                if self.bytes + size <= self.limit:
                    break
        self._stages[key] = value
        self.bytes += size
        self._stage_bytes += size
        return value

    def paired_stage(self, pair: tuple[int, int], level: int, compute: Callable[[], tuple[_T, _T]]) -> tuple[_T, _T]:
        """Cache the two independent results of a batched backbone without changing its batch size.

        Some convolution algorithms round differently at batch one. On a miss run the normal pair once.
        Each returned half must own its storage so that one entry cannot retain the evicted half.
        """
        both = None

        def missing(side: int) -> _T:
            nonlocal both
            if both is None:
                both = compute()
            return both[side]

        first = self.stage(pair[0], level, lambda: missing(0))
        # A final cache hit releases the entry immediately. A self-pair can still read the local result.
        second = first if pair[0] == pair[1] else self.stage(pair[1], level, lambda: missing(1))
        return first, second

    def done(self, pair: tuple[int, int]) -> None:
        """After the next pair of the list: free its images without later pairs, then down to the limit."""
        for image in set(pair):
            self.uses[image].pop()
            if not self.uses[image]:
                self._drop(image)
        while self.bytes > self.limit and self.kept:
            self._drop(max(self.kept, key=lambda image: self.uses[image][-1]))

    def _drop(self, image: int) -> None:
        if image in self.kept:
            self.bytes -= self.size(self.kept.pop(image))
            if self._stages:
                for key in [k for k in self._stages if k[0] == image]:
                    self._discard(key)


class DecodedImages:
    """The files among `images` decoded in background threads ahead of `pairs`, each kept while later pairs need it.

    Decoded arrays stay in host memory within `limit` bytes (the `PairCache` rule; a dropped file is decoded again);
    other inputs (arrays, tensors) are passed through. Use as a context manager; `done` after each pair, in order.
    """

    def __init__(
        self,
        images: Sequence[ImageLike],
        pairs: Sequence[tuple[int, int]],
        limit: int,
        skip: Callable[[int], bool] = lambda _: False,
        ahead: int = 8,
    ) -> None:
        """`skip(image)`: not worth decoding ahead now; `ahead`: files decoding at most at once, for the next pairs."""
        self.images, self.pairs, self.skip, self.ahead, self.position = images, pairs, skip, ahead, 0
        self.cache = PairCache(pairs, limit, lambda a: a.nbytes if isinstance(a, np.ndarray) else 0)
        self.pending: dict[int, Future[np.ndarray]] = {}
        self.pool = ThreadPoolExecutor(4, thread_name_prefix="fastforks-read")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    def get(self, image: int) -> ImageLike:
        """An image of the next pair, decoded if it is a file."""
        for later in self.pairs[self.position : self.position + self.ahead]:
            for i in later:
                source = self.images[i]
                if len(self.pending) < self.ahead and isinstance(source, _FILE) and not self._known(i):
                    self.pending[i] = self.pool.submit(decode_image, source)
        source = self.images[image]
        if not isinstance(source, _FILE):
            return source
        future = self.pending.pop(image, None)
        return self.cache.get(image, future.result if future else lambda: decode_image(source))

    def done(self, pair: tuple[int, int]) -> None:
        """After each pair (with or without `get`): free files without later pairs, then down to the limit."""
        self.cache.done(pair)
        self.position += 1

    def _known(self, image: int) -> bool:
        return image in self.cache.kept or image in self.pending or self.skip(image)
