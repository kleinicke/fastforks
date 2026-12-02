"""track_on on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.tracking._runner import Runner

from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.tracking._runner import Context


class MlxPortable(Runner):
    """The network in MLX operations (`mlx_net`: no exported graph, no PyTorch network)."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the MLX network from the conversion cache (the checkpoint only on a miss)."""
        super().__init__(ctx)
        from fastforks._core.mlx import convert_cached, request_cache  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def cold() -> tuple[dict, dict]:
            sd = ctx.state_arrays(0, strip="")
            sd.update({f"backbone.vit_encoder.dinov3.{k}": v for k, v in ctx.state_arrays(1, strip="").items()})
            return mlx_net.prepare(sd), {}

        found = convert_cached(ctx, mlx_net.LAYOUT, cold, dtype=ctx.dtype, fp32=mlx_net.fp32, sources=mlx_net.SOURCES)
        p = ctx.params
        self.net = mlx_net.MlxTrackOn(
            found.arrays,
            ctx.dtype,
            size=(p.height, p.width),
            vit_scale=p.vit_scale,
            memory=p.memory,
            support_grid=p.support_grid,
        )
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
