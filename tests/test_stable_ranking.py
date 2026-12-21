"""All host rankers preserve full stable order, including ties at the selection boundary."""

import numpy as np
import pytest

from fastforks.shared.ranking import top_k_stable


@pytest.mark.parametrize("shape", [(4,), (1000,), (1, 1000), (2, 256), (7, 1000), (0, 1000), (3, 5, 1024), (17, 8192)])
@pytest.mark.parametrize("k", [0, 1, 5, 199, 512, 1001])
def test_stable_ranking(shape: tuple[int, ...], k: int) -> None:
    rng = np.random.default_rng(42)
    values = rng.integers(-100, 100, shape).astype(np.float32)
    for scores in [values, values[..., ::-1], np.zeros_like(values)]:
        scores[..., ::23] = np.nan
        scores[..., ::47] = np.inf
        scores[..., ::79] = -np.inf
        np.testing.assert_array_equal(top_k_stable(scores, k), np.argsort(-scores, axis=-1, kind="stable")[..., :k])
