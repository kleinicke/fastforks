"""RoMa v2 on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

`mlx_net.Engine` is built by `mlx_port.recorded`: the first load builds the torch network (checkpoint, folded
BatchNorms), converts its weights into the conversion cache and freezes its structure; every later load reads both
back. The rope and position tables are computed in MLX from the cached `periods`, `omega` and `scale`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from fastforks.matching._runner import Runner

from .params import Params, validate_sizes

if TYPE_CHECKING:
    from fastforks.matching._runner import Context

LAYOUT = "romav2-v1"


class MlxPortable(Runner):
    """The dense matching pipeline on Apple MLX, including its optional fine pass."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params
    module = Runner.module  # the MLX engine is not exportable

    def __init__(self, ctx: Context) -> None:
        """Build the MLX engine from the conversion cache (the first load converts the checkpoint)."""
        super().__init__(ctx)
        validate_sizes(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        params, kernels = ctx.params, ctx.mode == "kernels"
        self.engine = mlx_port.recorded(
            ctx,
            LAYOUT,
            lambda net: mlx_net.Engine(net, params, kernels=kernels, float16=ctx.dtype == "float16"),
            real=lambda: _net(ctx, weights=True),
            skeleton=lambda: _net(ctx, weights=False),
            sources=(Path(mlx_net.__file__), Path(__file__)),
        )
        request_cache(self, 256)

    def __call__(self, image1: np.ndarray, image2: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner: NumPy where the base is torch-typed
        """Return pixel coordinates and overlap for the first image."""
        a, b = (np.asarray(x, np.float32) for x in (image1, image2))
        return self.engine(a, b)


def _net(ctx: Context, *, weights: bool) -> object:
    """The folded float32 torch network (torch: a conversion-cache miss, or the skeleton's fallback)."""
    import torch  # noqa: PLC0415 - a miss only

    from .model import RoMaV2, _checkpoint, fold_batch_norms  # noqa: PLC0415

    if weights:
        with torch.device("meta"):
            net = RoMaV2()
        net.load_state_dict(_checkpoint(net, ctx), assign=True)
    else:
        net = RoMaV2()
    net.eval().requires_grad_(requires_grad=False)
    net.refiner_features.float()
    cast("torch.nn.ModuleDict", net.refiners).float()
    fold_batch_norms(net)
    return net


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
