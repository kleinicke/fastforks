"""GIMM-VFI on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from fastforks.interpolation._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.interpolation._runner import Context

CACHE_MB = 512  # fixed: MLX buffer cache asked for (`request_cache`); warm 544 x 960 fp16 x1.12 / x1.06 at 128 / 256


class MlxPortable(Runner):
    """The network in `mlx.core` operations and Metal kernels (`mlx_net`).

    float32, or float16 features and convolutions with the flows, the warps, the splat and the SIREN in float32 (the
    SIREN is float32 on purpose: `Portable` runs it in float16). `flow_scale != 1` (a resized flow part) runs the
    graph translation of the PyTorch network (`model.GRAPH_RUNNERS`) on CPU tensors: that option imports torch.
    """

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        self.bridge: Any = None  # the torch graph runner of the `flow_scale` option
        if ctx.params.flow_scale != 1:
            import torch  # noqa: PLC0415 - only for this option

            from .model import GRAPH_RUNNERS  # noqa: PLC0415

            self.bridge = GRAPH_RUNNERS["portable_mlx"](dataclasses.replace(ctx, device=torch.device("cpu")))
            return
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        def build() -> dict:
            from .model import _loaded  # noqa: PLC0415 - a cache miss only: imports torch

            return mlx_net.prepare(_loaded(ctx))

        p = converted(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype, fp32=mlx_net.fp32)
        self.net = mlx_net.Net(p, ctx.dtype, ctx.params.iters)
        request_cache(self, CACHE_MB)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner
        self, image1: np.ndarray, image2: np.ndarray, timestep: float
    ) -> dict[str, np.ndarray]:
        """The frame at `timestep` of a padded batch."""
        if timestep in (0.0, 1.0):  # as `Portable`
            return {"frame": (image1 if timestep == 0.0 else image2).copy()}
        if self.bridge is not None:
            import torch  # noqa: PLC0415 - the `flow_scale` option

            out = self.bridge(torch.from_numpy(image1), torch.from_numpy(image2), timestep)["frame"]
            return {"frame": out.float().numpy()}
        return {"frame": self.net(image1, image2, timestep)}


RUNNERS = {"portable_mlx": MlxPortable}
