"""LingBot-Depth on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.preprocess import IMAGENET_MEAN, IMAGENET_STD
from fastforks.depth._runner import Runner

from .params import PATCH, Params

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the ViT over image and depth tokens, the neck and the heads in MLX operations.

    NumPy in and out (`arrays`), no PyTorch network: the image resize (bilinear, antialiased, with torch's weights) and
    the depth prompt's nearest resize and log run on the GPU and the host; each sample's ViT runs on its own token
    count (the depth tokens gathered, no key mask). Float32 or fp16 (float32 residual stream and top level, see
    `mlx_net`).
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    prompt_depth = "required"
    prompt_sparse = True
    cache_mb = 64  # MLX buffer cache request (MB): 64 to 512 measured the same end to end

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        def build() -> dict[str, Any]:
            return mlx_net.prepare(ctx.state_arrays(key="model"))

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
        """Metric depth and mask `[B, H, W]` of a `[B, 3, H, W]` float32 batch and its depth maps `[B, 1, h, w]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - Metal kernels

        from . import mlx_net  # noqa: PLC0415

        p = self.ctx.params
        h, w = image.shape[-2:]
        rows, cols = mlx_net.grid(h, w, p.resolution_level)
        x = mlx_resize.antialias(mx.array(image), (rows * PATCH, cols * PATCH), "bilinear", IMAGENET_MEAN, IMAGENET_STD)
        cells, tok = mlx_net.depth_input(prompt_depth, rows, cols)
        depth, mask = self.engine(x, cells, tok, rows, cols, w / h, (h, w), exp=p.exp_output)
        mx.eval(depth, mask)
        return {"depth": np.asarray(depth), "mask": np.asarray(mask)}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
