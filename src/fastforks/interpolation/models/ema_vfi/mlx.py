"""EMA-VFI on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from fastforks.interpolation._runner import Runner

from ._host import window_constants
from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.interpolation._runner import Context


class MlxPortable(Runner):
    """The network in `mlx.core` operations and Metal kernels (`mlx_net`), float32 or float16 features."""

    Params = Params
    arrays = "numpy"
    batch = 1
    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        if ctx.params.flow_scale != 1:
            msg = f"flow_scale={ctx.params.flow_scale} needs PyTorch: load with device='mps'"
            raise ValueError(msg)
        from fastforks._core.mlx import converted  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        def build() -> dict:
            from .model import _loaded  # noqa: PLC0415 - a cache miss only: imports torch

            return mlx_net.prepare(_loaded(ctx))

        p = converted(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype, fp32=mlx_net.fp32)
        params = ctx.params
        constants = partial(window_constants, params.window)
        self.net = mlx_net.Net(p, params.depths, params.window, ctx.dtype, constants, tta=params.tta)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner
        self, image1: np.ndarray, image2: np.ndarray, timestep: float
    ) -> dict[str, np.ndarray]:
        """The frame at `timestep` of a padded batch."""
        return {"frame": self.net(image1, image2, timestep)}


RUNNERS = {"portable_mlx": MlxPortable}
