"""TAPIR / BootsTAPIR on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.tracking._runner import NoParams, Runner

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.tracking._runner import Context

FRAME_CHUNK = 16  # fixed: memory chunking of the feature pass, not an architecture value
QUERY_CHUNK = 64  # fixed: as upstream offline: half the peak memory of 256 at the same speed


class MlxPortable(Runner):
    """The network in MLX operations (`mlx_net`: no exported graph, no PyTorch network)."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = NoParams

    def __init__(self, ctx: Context) -> None:
        """Build the MLX network from the conversion cache (the checkpoint only on a miss)."""
        super().__init__(ctx)
        from fastforks._core.mlx import convert_cached, request_cache  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        found = convert_cached(
            ctx,
            mlx_net.LAYOUT,
            lambda: (mlx_net.prepare(ctx.state_arrays(strip="")), {}),
            dtype=ctx.dtype,
            fp32=lambda k: mlx_net.fp32(k, extra=ctx.variant.id == "bootstapir"),
            sources=mlx_net.SOURCES,
        )
        self.net = mlx_net.MlxTapir(found.arrays, ctx.dtype, frame_chunk=FRAME_CHUNK, query_chunk=QUERY_CHUNK)
        request_cache(self, 256)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner
        self, frames: Callable[[int], np.ndarray], n: int, size: tuple[int, int], queries: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Tracks and visibility of the queries."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        tracks, visibility = self.net(
            lambda t: mx.array(np.asarray(frames(t), np.float32)), n, size, mx.array(np.asarray(queries, np.float32))
        )
        return {"tracks": np.asarray(tracks, np.float32), "visibility": np.asarray(visibility, np.float32)}


RUNNERS = {"portable_mlx": MlxPortable}
