"""Sapiens2 normals on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Runner

from .params import _CAMERA, LEVELS, NORM_EPS, PATCH, Params, fit

if TYPE_CHECKING:
    from fastforks.depth._runner import Context

_MLX_CACHE_MB = 1024  # fixed: MLX buffer cache; the decoder's large maps are reused, not allocated zeroed per call


class Mlx(Runner):
    """The network written in MLX operations (`mlx_net`); the pre- and post-processing in MLX too."""

    arrays = "numpy"
    batch = None
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"sapiens2_normal: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = norm

        def skeleton() -> object:
            from .net import Sapiens2  # noqa: PLC0415 - imports torch: only without a stored structure

            return Sapiens2(ctx.params)

        def real() -> object:
            from .model import _load  # noqa: PLC0415 - imports torch: a first conversion only

            return _load(ctx)

        self.net = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.Network(net, ctx.dtype, ctx.params.grid),
            real=real,
            skeleton=skeleton,  # ty: ignore[invalid-argument-type]
            sources=mlx_net.SOURCES,
        )
        request_cache(self, _MLX_CACHE_MB)

    def __call__(self, image: np.ndarray, intrinsics: np.ndarray | None) -> dict[str, np.ndarray]:  # noqa: ARG002 - unused  # ty: ignore[invalid-method-override] - an array runner
        """Unit surface normals `[B, H, W, 3]` of a `[B, 3, H, W]` batch (camera frame)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_bilinear  # noqa: PLC0415 - imports mlx

        gh, gw = self.ctx.params.grid
        size = image.shape[-2:]
        nh, nw, top, left = fit(*size, gh, gw)
        x = mx.array(image, dtype=mx.float32).transpose(0, 2, 3, 1)
        if (nh, nw) != tuple(size):
            x = mx.clip(mx.round(mlx_bilinear.resize(x * LEVELS, (nh, nw))), 0, LEVELS) / LEVELS
        x = mx.pad(
            x, [(0, 0), (top, gh * PATCH - nh - top), (left, gw * PATCH - nw - left), (0, 0)]
        )  # 0 before the normalisation
        mean, std = (mx.array(v, dtype=mx.float32) for v in self.norm)
        n = self.net(((x - mean) / std).transpose(0, 3, 1, 2)).astype(mx.float32)  # [B, H, W, 3]
        n = n / mx.maximum(mx.sqrt(mx.sum(mx.square(n), axis=-1, keepdims=True)), NORM_EPS)
        n = mlx_bilinear.resize(n[:, top : top + nh, left : left + nw], tuple(size))
        return {"normals": np.array(n * mx.array(_CAMERA, dtype=mx.float32))}


RUNNERS = {"portable_mlx": Mlx}
