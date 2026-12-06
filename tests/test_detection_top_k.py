"""`top_k_stable` is `np.argsort(-v, kind="stable")[:k]` (ties by ascending index, NaN last), without the full sort."""

import numpy as np
import pytest

from fastforks.detection._nms_host import top_k_stable


@pytest.mark.parametrize("kind", ["normal", "ties", "signed_zero", "nan", "inf"])
def test_matches_stable_argsort(kind: str) -> None:
    rng = np.random.default_rng(0)
    for _ in range(100):
        n, k = int(rng.integers(1, 3000)), int(rng.integers(1, 800))
        v = rng.standard_normal(n).astype(np.float32)
        if kind == "ties":
            v = rng.integers(0, 5, n).astype(np.float32)
        elif kind == "signed_zero":
            v = np.where(rng.random(n) < 0.5, 0.0, -0.0).astype(np.float32)
        elif kind in {"nan", "inf"}:
            v[rng.random(n) < 0.02] = np.nan if kind == "nan" else np.inf
        np.testing.assert_array_equal(top_k_stable(v, k), np.argsort(-v, kind="stable")[:k])
