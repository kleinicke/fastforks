"""`auto_layer_norm` against `mx.fast.layer_norm`: the row kernel at the widths where it is used, MLX's elsewhere."""

import pytest

mx = pytest.importorskip("mlx.core")

from fastforks.kernels.graph_mlx import ops  # noqa: E402

pytestmark = pytest.mark.mlx


@pytest.mark.parametrize("dtype", ["float16", "float32", "bfloat16"])
@pytest.mark.parametrize("channels", [32, 96, 180, 192, 256, 384, 512, 768])
@pytest.mark.parametrize("affine", [True, False])
def test_matches_fast_layer_norm(dtype, channels, affine):
    dt = getattr(mx, dtype)
    x = (mx.random.normal((2, 33, channels)) * 3 + 1).astype(dt)
    w = mx.random.normal((channels,)).astype(dt) if affine else None
    b = mx.random.normal((channels,)).astype(dt) if affine else None
    got = ops.auto_layer_norm(x, w, b, 1e-6)
    ref = mx.fast.layer_norm(
        x.astype(mx.float32),
        None if w is None else w.astype(mx.float32),
        None if b is None else b.astype(mx.float32),
        1e-6,
    )
    assert got.shape == x.shape
    assert got.dtype == x.dtype
    tol = {"float16": 2e-2, "bfloat16": 1.5e-1, "float32": 1e-4}[dtype]
    assert float(mx.abs(got.astype(mx.float32) - ref).max()) < tol


def test_other_weight_dtype_keeps_mlx_kernel():
    x = mx.random.normal((5, 96)).astype(mx.float16)
    w = mx.random.normal((96,))
    got = ops.auto_layer_norm(x, w, w, 1e-6)
    assert mx.array_equal(got, mx.fast.layer_norm(x, w, w, 1e-6))
