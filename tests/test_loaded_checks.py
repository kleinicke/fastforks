"""`loaded_checks.size_cache_problems` finds a cache without a bound, and only that."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import family_smoke
import loaded_checks
from fastforks._core.bench import BenchSize

MIB = 2**20


@pytest.mark.parametrize(
    ("held", "found"),
    [
        ([20, 28, 33, 32, 29, 29, 31, 30, 29, 30, 31, 30, 31], False),  # full after three sizes
        ([20 + i for i in range(13)], True),  # one MiB more for every size
    ],
)
def test_size_caches(held: list[int], *, found: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    class Model:
        def size_range(self) -> SimpleNamespace:
            return SimpleNamespace(multiple=8)

        def __call__(self, side: int) -> None:
            calls.append(side)

    monkeypatch.setattr(family_smoke, "_size", lambda _model: BenchSize(64, 64))
    monkeypatch.setattr(loaded_checks, "bench_inputs", lambda _model, size: ((size.height,), {}))
    monkeypatch.setattr(loaded_checks, "_allocated", lambda: held[len(calls) - 1] * MIB)
    assert bool(loaded_checks.size_cache_problems(Model())) == found
    assert calls == sorted(calls, reverse=True)
    assert len(set(calls)) == 13
