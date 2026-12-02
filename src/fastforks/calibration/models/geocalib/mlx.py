"""GeoCalib on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The network is `mlx_net.Engine`'s; the pre-processing and the Levenberg-Marquardt camera fit are `host`'s (the
equations of `model.preprocess` and `net.lm_optimizer`, pinhole camera model).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.calibration._runner import Runner

from . import host
from .params import Params

if TYPE_CHECKING:
    from fastforks.calibration._runner import Context


class MlxPortable(Runner):
    """The perspective-field network in MLX operations (`mlx_net`); the fit and the camera in NumPy."""

    arrays = "numpy"
    Params = Params
    dtypes = ("float32", "float16")
    batch = None
    cache_mb = 128  # the default: the net is small (MSCAN-L at ~320 px) with two full-resolution heads

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network (no PyTorch network)."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        p32 = converted(
            ctx,
            mlx_net.LAYOUT,
            lambda: mlx_net.prepare(ctx.state_arrays(key="model")),
            dtype=ctx.dtype,
            fp32=mlx_net.fp32,
        )
        self.engine = mlx_net.Engine(p32, ctx.dtype)
        request_cache(self, self.cache_mb)

    def _fields(self, x: np.ndarray) -> list[np.ndarray]:
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        outs = self.engine(mx.array(np.ascontiguousarray(x, np.float32)))
        mx.eval(outs)
        return [np.array(o) for o in outs]

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Camera and gravity of `[B, 3, H, W]` RGB in `[0, 1]`."""
        from .mlx_fit import GpuFit  # noqa: PLC0415 - imports mlx

        return host.calibrate(image, self.ctx.params, self._fields, GpuFit)


RUNNERS = {"portable_mlx": MlxPortable}
