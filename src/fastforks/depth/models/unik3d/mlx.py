"""UniK3D on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import OptionsError
from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Runner
from fastforks.shared.mlx_resample import net_intrinsics

from .params import LEVELS, Params, geometry

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the DINOv2 encoder, the camera, the decoder and the heads in MLX operations.

    NumPy in and out (`arrays`): the normalisation, padding and resize to the network size and the resize back
    (cropped) are gathers on the GPU (`mlx_net`), the geometry is `params.geometry`'s. The predicted camera (no
    intrinsics) and the given one both run on MLX. Float32 or fp16 (the camera part stays float32).
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    intrinsics = "optional"
    cache_mb = 128  # MLX buffer cache request (MB)

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        if not 0 <= ctx.params.resolution_level < LEVELS:
            msg = f"UniK3D: resolution_level must be 0-{LEVELS - 1}, got {ctx.params.resolution_level}"
            raise OptionsError(msg)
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
        """Metric depth, points and confidence of a batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra

        g = geometry(*image.shape[-2:], self.ctx.params.resolution_level)
        k_net = None
        if intrinsics is not None:  # upstream shifts by the padding, fastforks scales by the actual resize per axis
            k_net = net_intrinsics(intrinsics, g.paddings, (g.net[1] / g.padded[1], g.net[0] / g.padded[0]))
        mean, std = mean_std(self.ctx.io)  # ty: ignore[not-iterable]  # ImageNet statistics
        out = self.engine(image, g, k_net, mean, std, confidence=self.ctx.params.confidence)
        mx.eval(out)
        return {k: np.asarray(v) for k, v in out.items()}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
