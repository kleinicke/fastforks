"""Omni-DC on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.depth._runner import Runner

from .params import Params

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): every stage hand-written in MLX operations (`mlx_net`), the CG solve included.

    NumPy in and out (`arrays`), no PyTorch network: Depth Anything V2, the RGB-D backbone, the update block, the
    conjugate-gradient solve in the block domain, the convex upsampling and the DySPN steps (Metal kernels). The input
    padding and the sparse-depth statistics run on the host while the GPU runs the monocular network. Float16 keeps
    the groups of `mlx_net.GROUP_FP32` in float32.
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    prompt_depth = "required"
    prompt_sparse = True
    prompt_scale = True
    cache_mb = 128  # MLX buffer cache request (MB): 128 / 256 / 512 MB warm within 1 % at 994x1482

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        def build() -> dict[str, Any]:
            return mlx_net.prepare(ctx.state_arrays())

        self.engine = mlx_net.Engine(
            converted(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype, fp32=mlx_net.fp32), ctx.dtype
        )
        request_cache(self, self.cache_mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: np.ndarray,
        _intrinsics: np.ndarray | None,
        prompt_depth: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Metric depth `[B, H, W]` of a `[B, 3, H, W]` float32 batch and its sparse depth maps `[B, 1, h, w]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        h, w = image.shape[-2:]
        x, dep = mlx_net.host_inputs(image, prompt_depth)
        depth = self.engine(x, dep)[:, :h, :w]
        mx.eval(depth)
        return {"depth": np.asarray(depth)}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
