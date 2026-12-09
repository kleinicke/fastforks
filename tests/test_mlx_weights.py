"""`shared.mlx_weights.Weights`: the streamed reads equal the resident ones, from any thread."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import pytest

pytest.importorskip("mlx.core")

from fastforks._core.mlx import mx
from fastforks.shared.mlx_weights import Weights

if TYPE_CHECKING:
    from pathlib import Path


def test_stream_casts_as_take_from_any_thread(tmp_path: Path) -> None:
    path = tmp_path / "w.safetensors"
    values = mx.array(np.random.default_rng(0).standard_normal((64, 32), np.float32)).astype(mx.bfloat16)
    mx.save_safetensors(str(path), {"w": values, "n": mx.arange(4, dtype=mx.int32)})
    w = Weights(path)

    def read() -> tuple[np.ndarray, np.ndarray, mx.Dtype, mx.Dtype]:
        got = w.stream(("w", "n"), mx.float16)
        mx.async_eval(got)
        out = got["w"] * 2  # the default stream's use of a tensor cast on the side stream
        mx.eval(out, got)
        return np.array(out), np.array(got["n"]), got["w"].dtype, got["n"].dtype

    with ThreadPoolExecutor(1) as pool:
        results = [read(), pool.submit(read).result(), read()]
    want = np.array(values.astype(mx.float16) * 2)
    for out, n, dtype, ndtype in results:
        np.testing.assert_array_equal(out, want)
        np.testing.assert_array_equal(n, np.arange(4))
        assert (dtype, ndtype) == (mx.float16, mx.int32)
    assert "w" in w  # streaming keeps the key available
