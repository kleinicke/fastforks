"""FILM on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.interpolation._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.interpolation._runner import Context


class MlxPortable(Runner):
    """The network in `mlx.core` operations and Metal kernels (`mlx_net`), float32 or float16 features."""

    Params = Params
    arrays = "numpy"
    batch = None
    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        def build() -> dict:
            from .model import _loaded  # noqa: PLC0415 - a cache miss only: imports torch

            return mlx_net.prepare(_loaded(ctx))

        p = converted(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype)
        params = ctx.params
        self.net = mlx_net.Net(
            p, ctx.dtype, levels=params.pyramid_levels, fusion_levels=params.fusion_levels, sub_levels=params.sub_levels
        )

    def __call__(  # ty: ignore[invalid-method-override] - an array runner
        self, image1: np.ndarray, image2: np.ndarray, timestep: float
    ) -> dict[str, np.ndarray]:
        """The frame at `timestep` of a padded batch."""
        return {"frame": self.net(image1, image2, timestep)}


RUNNERS = {"portable_mlx": MlxPortable}
