"""Depth Pro on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

`model._prepare` / `_finish` on NumPy arrays (bilinear resizes by `mlx_bilinear`); the network is `mlx_net`'s,
its arrays from the conversion cache. A converting load reads the checkpoint through `model._net` (torch).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.preprocess import scale_host
from fastforks.depth._runner import Runner

from .params import MAX_INV, MIN_INV, SIZE

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


def _resize(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear (`align_corners=False`) `[1, C, h, w]` -> `[1, C, *size]` through MLX."""
    from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
    from fastforks.shared import mlx_bilinear  # noqa: PLC0415 - imports mlx

    nhwc = mx.array(np.ascontiguousarray(x.transpose(0, 2, 3, 1)))
    return np.array(mlx_bilinear.resize(nhwc, size)).transpose(0, 3, 1, 2)


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the ViTs, the decoder and the heads in MLX array operations (`mlx_net`).

    float32, or float16 with the head's last convolution and the field-of-view head in float32.
    """

    arrays = "numpy"
    batch = 1  # `mlx_net` is one image; the core splits a batch
    dtypes = ("float32", "float16")
    intrinsics = "optional"  # given intrinsics replace the FOV estimate (fx)

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        def build() -> dict:
            from .model import _net  # noqa: PLC0415 - torch

            return mlx_net.prepare(_net(ctx))

        p = converted(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype, fp32=mlx_net.FP32)
        self.net = mlx_net.Net(p, ctx.dtype)

    def __call__(self, image: np.ndarray, intrinsics: np.ndarray | None) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Depth (and intrinsics when none are given) of one image."""
        h, w = image.shape[-2:]
        x = scale_host(image.astype(np.float32), self.ctx.io)
        if x.shape[-2:] != (SIZE, SIZE):
            x = _resize(x, (SIZE, SIZE))
        cid, fov = self.net(x, with_fov=intrinsics is None)
        if intrinsics is not None:
            f = intrinsics[:, 0, 0].astype(np.float32).reshape(1, 1, 1, 1)
        else:
            assert fov is not None  # noqa: S101 - computed when no intrinsics are given
            f = (0.5 * w / np.tan(0.5 * np.deg2rad(fov.astype(np.float32).reshape(1, 1, 1, 1)))).astype(np.float32)
        inv = cid.astype(np.float32) * (w / f)
        if inv.shape[-2:] != (h, w):
            inv = _resize(inv, (h, w))
        res = {"depth": 1.0 / np.clip(inv[:, 0], MIN_INV, MAX_INV)}
        if intrinsics is None:
            k = np.zeros((1, 3, 3), np.float32)
            k[:, 0, 0] = k[:, 1, 1] = f.reshape(1)
            k[:, 0, 2], k[:, 1, 2], k[:, 2, 2] = (w - 1) / 2, (h - 1) / 2, 1.0  # OpenCV pixel centres
            res["intrinsics"] = k
        return res


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
