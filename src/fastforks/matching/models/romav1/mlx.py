"""RoMa v1 on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The network is `mlx_net.MlxRoma` (hand-written, no exported graph); the VGG / decoder and the DINOv2 weights come from
the conversion caches (the checkpoints, and torch, only on a miss). Both images of a batch run pair by pair.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.matching._runner import Runner

from .params import Params, check_sizes

if TYPE_CHECKING:
    from fastforks.matching._runner import Context

CACHE_MB = 128  # fixed: measured


class MlxPortable(Runner):
    """The network in MLX operations (`mlx_net`: no exported graph)."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params
    module = Runner.module  # the MLX network is not exportable

    def __init__(self, ctx: Context) -> None:
        """Build the MLX network from the conversion caches (the checkpoints only on a miss)."""
        super().__init__(ctx)
        check_sizes(ctx)
        from fastforks._core.mlx import convert_cached, request_cache  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        arrays = convert_cached(
            ctx,
            mlx_net.LAYOUT,
            lambda: (mlx_net.prepare(ctx.state_arrays(0)), {}),
            dtype=ctx.dtype,
            fp32=mlx_net.fp32,
            sources=mlx_net.SOURCES,
        ).arrays
        dino = convert_cached(
            ctx,
            mlx_net.DINO_LAYOUT,
            lambda: (mlx_net.prepare_dino(ctx.state_arrays(1)), {}),
            dtype=ctx.dtype,
            fp32=mlx_net.DINO_FP32,
            weights=1,
            sources=mlx_net.DINO_SOURCES,
        ).arrays
        self.net = mlx_net.MlxRoma(arrays, dino, ctx.dtype)
        request_cache(self, CACHE_MB)

    def __call__(self, image1: np.ndarray, image2: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner: NumPy where the base is torch-typed
        """Warp and certainty of a batch (`[B, 3, H, W]` in 0..1)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        p = self.ctx.params
        a, b = (mx.array(np.asarray(x, np.float32)) for x in (image1, image2))
        warp, certainty = self.net(a, b, p.coarse_size, p.fine_size)
        return {"warp": np.array(warp), "certainty": np.array(certainty)}


RUNNERS = {"portable_mlx": MlxPortable}
