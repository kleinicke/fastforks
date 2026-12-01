"""UniDepth V2 on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Runner

from .params import Params, geometry

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the DINOv2 encoder, the camera, the decoder and the heads in MLX operations.

    NumPy in and out (`arrays`), no PyTorch network: the normalisation, padding and resize to the network size and the
    resize back (cropped) are gathers on the GPU (`mlx_net`), the geometry (padding, network size) is `geometry`'s.
    Both paths run on MLX, the predicted camera (no intrinsics) and the given one. Float32 or fp16 (float32 residual
    stream, camera and ray embedding, see `mlx_net`).
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    intrinsics = "optional"
    cache_mb = 128  # MLX buffer cache request (MB): 64 to 512 MB warm within 1 % at 994x1482 (fp16 and fp32)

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
        self, image: np.ndarray, intrinsics: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """Metric depth, points, confidence and (without given intrinsics) estimated intrinsics of a batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        g = geometry(*image.shape[-2:])
        k_net = None if intrinsics is None else mlx_net.net_intrinsics(intrinsics, g.paddings, g.scales)
        mean, std = mean_std(self.ctx.io)  # ty: ignore[not-iterable]  # ImageNet statistics
        out = self.engine(image, g.paddings, g.padded, g.net, k_net, mean, std, confidence=self.ctx.params.confidence)
        mx.eval(out)
        return {k: np.asarray(v) for k, v in out.items()}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
