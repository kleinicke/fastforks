"""Bounded reuse of independent per-view image features across overlapping reconstructions."""

from __future__ import annotations

import math
from collections import defaultdict
from functools import partial
from itertools import groupby
from typing import TYPE_CHECKING, cast

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    import torch

    from fastforks._core.image import ImageLike
    from fastforks.multiview._api import Images, MultiViewModel, MultiViewResult
    from fastforks.multiview._runner import ViewEncoder
else:
    torch = lazy("torch")


class _ViewCache:
    """Feature rows for consecutive groups of the same width, owned by a single iterator."""

    def __init__(
        self,
        groups: list[tuple[int, ...]],
        budget: int,
        encode: Callable[[torch.Tensor], torch.Tensor],
        load: Callable[[list[int]], torch.Tensor],
    ) -> None:
        self.groups, self.budget = groups, budget
        self.encode, self.load = encode, load
        self.kept: dict[int, torch.Tensor] = {}
        self.capacity: int | None = None
        self.size: tuple[int, ...] | None = None
        self.uses: dict[int, list[int]] = defaultdict(list)
        for pos in reversed(range(len(groups))):
            for i in set(groups[pos]):
                self.uses[i].append(pos)

    def _fill(self, pos: int, x: torch.Tensor) -> dict[int, torch.Tensor]:
        """Keep encoder batch geometry fixed. Fill spare slots with missing views of upcoming scenes."""
        group = self.groups[pos]
        missing = [i for i in dict.fromkeys(group) if i not in self.kept]
        if not missing:
            return {}
        spare = len(group) - len(missing)
        # Look at most one batch-width ahead, enough to fill the batch even
        # on a sliding window with a single new image at each step.
        extra: list[int] = []
        if self.capacity is not None and self.capacity >= len(group):
            known = set(group).union(self.kept)
            for upcoming in self.groups[pos + 1 : pos + 1 + len(group)]:
                extra.extend(i for i in dict.fromkeys(upcoming) if i not in known)
                if len(extra) >= spare:
                    del extra[spare:]
                    break
                known.update(upcoming)
        if not extra:
            return dict(zip(group, self.encode(x), strict=True))
        other = self.load(extra)
        if other.shape[1:] != x.shape[2:]:
            msg = "Overlapping groups need views of one size"
            raise InputError(msg)
        rows = [x[0, group.index(i)] for i in missing]
        rows.extend(other.unbind(0))
        rows.extend(x[0, : spare - len(extra)].unbind(0))
        features = self.encode(torch.stack(rows)[None])
        return dict(zip(missing + extra, features, strict=False))

    def tokens(self, pos: int, x: torch.Tensor) -> torch.Tensor:
        """Only independent image features are reused. Downstream blocks receive fresh storage."""
        group = self.groups[pos]
        if self.capacity == 0:
            return self.encode(x)
        if self.size is not None and x.shape[2:] != self.size:
            msg = "Overlapping groups need views of one size"
            raise InputError(msg)
        self.size = tuple(x.shape[2:])
        if self.kept.keys().isdisjoint(group):
            result = self.encode(x)
            fresh = dict(zip(group, result, strict=True))
        else:
            fresh = self._fill(pos, x)
            result = torch.stack([fresh[i] if i in fresh else self.kept[i] for i in group])
        for i in set(group):
            self.uses[i].pop()
        self.capacity = self.budget // result[0].nbytes
        future = (i for i in self.kept.keys() | fresh.keys() if self.uses[i])
        retain = sorted(future, key=lambda i: self.uses[i][-1])[: self.capacity]
        # A slice would keep its whole batch alive. Evict before allocating replacements.
        self.kept = {i: self.kept[i] for i in retain if i in self.kept}
        for i in retain:
            if i not in self.kept:
                self.kept[i] = fresh[i].clone(memory_format=torch.contiguous_format)
        return result


def reconstruct(
    model: MultiViewModel, images: Images, groups: Sequence[Sequence[int]], cache_mb: float
) -> Iterator[MultiViewResult]:
    """Run unconditioned scenes in order. Never share poses, register tokens or predictions."""
    if isinstance(cache_mb, bool) or not math.isfinite(cache_mb) or cache_mb < 0:
        msg = "cache_mb must be finite and nonnegative"
        raise InputError(msg)
    r = model._runner  # noqa: SLF001 - task adapter
    encoded = getattr(r, "encoded_scene", None)
    if getattr(r, "staged", None) is not None or hasattr(r, "_ff_eager"):
        encoded = None
    encoder = cast("ViewEncoder", r)
    budget = int(cache_mb * 2**20)

    def load(ids: list[int]) -> torch.Tensor:
        raw = model._images([images[i] for i in ids])  # noqa: SLF001
        return encoder.resize(raw)[0]

    for width, run in groupby(groups, len):
        if width < r.min_views or (r.max_views is not None and width > r.max_views):
            msg = f"{model.variant.ref} does not accept groups of {width} views"
            raise InputError(msg)
        batch = [tuple(g) for g in run]
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(images) for g in batch for i in g):
            msg = f"Expected integer view indices in [0, {len(images)})"
            raise InputError(msg)
        cache = _ViewCache(batch, budget, encoder.encode_views, load) if encoded and budget and len(batch) > 1 else None
        for pos, group in enumerate(batch):
            views: list[ImageLike] = [images[i] for i in group]
            if cache is None or encoded is None:
                yield model(views)
            else:
                yield model._predict_views(partial(encoded, encode=partial(cache.tokens, pos)), views)  # noqa: SLF001
