"""MiDaS v3.1 on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Runner

from .params import Params, network_size

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the BEiT trunk and the DPT decoder in MLX operations.

    NumPy in and out (`arrays`), no PyTorch network: both bicubic resizes run as Metal kernels. Float32 or fp16 (fp32
    output convolution, the head scaled by `HEAD_SCALE`).
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    cache_mb = 128

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared.midas_beit import mlx_net  # noqa: PLC0415

        p32 = converted(
            ctx, mlx_net.LAYOUT, lambda: mlx_net.prepare(ctx.state_arrays()), dtype=ctx.dtype, fp32=mlx_net.fp32
        )
        self.engine = mlx_net.Engine(p32, ctx.dtype)
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"midas: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = tuple(np.asarray(v, np.float32).ravel().tolist() for v in norm)
        request_cache(self, self.cache_mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: np.ndarray,
        intrinsics: np.ndarray | None,  # noqa: ARG002 - unused
    ) -> dict[str, np.ndarray]:
        """Relative inverse depth `[B, H, W]` of a `[B, 3, H, W]` float32 batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - Metal kernels
        from fastforks.shared.midas_beit import mlx_net  # noqa: PLC0415

        x = mlx_resize.bicubic(mx.array(image), network_size(*image.shape[-2:], self.ctx.params.input_size), *self.norm)
        d = mlx_net.scale_back(self.engine(x))
        d = mlx_resize.bicubic(d[:, None], image.shape[-2:])[:, 0]
        mx.eval(d)
        return {"inverse_depth": np.asarray(d)}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
