"""MoGe on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The trunk (`mlx_net`), the MoGe-3 refiner (`mlx_refine`) and the bilinear resize of the maps run on the GPU, their
arrays read from the conversion cache (`mlx_convert` made them: a first converting load imports torch); the focal
length / shift fit and the unprojection are `params.finish`'s NumPy. `model.py` keeps the torch runners.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.depth._runner import Runner

from .params import DEPTH_RES, REFINE_STEPS, Params, check_camera, finish, grid, plane_axes

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): encoder, neck, heads, scale MLP and refiner as MLX operations (`mlx_net`).

    float32 or float16 trunk; the heads' full-resolution level, the scale MLP and the refiner stay float32.
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    intrinsics = "optional"

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached arrays and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import convert_cached  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net, mlx_refine  # noqa: PLC0415

        def build() -> tuple[dict, dict]:
            from . import mlx_convert  # noqa: PLC0415 - torch
            from .model import _FoldedTop, _net  # noqa: PLC0415 - torch

            net = _net(ctx)
            heads = {"points": net.points_head, "mask": net.mask_head, "normal": net.normal_head}
            return mlx_convert.prepare(net, {k: _FoldedTop(net.neck, m) for k, m in heads.items()})

        got = convert_cached(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype, fp32=mlx_net.fp32)
        self.trunk = mlx_net.Trunk(got.arrays, got.config, ctx.dtype, normals=ctx.params.normals)
        self.refiner = mlx_refine.MlxRefiner(got.arrays) if ctx.params.version == 3 else None  # noqa: PLR2004

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, intrinsics: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """Depth, points, mask, intrinsics (and normals) of a batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_bilinear  # noqa: PLC0415 - imports mlx

        b, _, h, w = image.shape
        check_camera(intrinsics, h, w)
        p = self.ctx.params
        rows, cols = grid(h, w, p.resolution_level)
        axes = [plane_axes(cols << i, rows << i, w / h) for i in range(5)]
        tops, scale, feat = self.trunk(image, rows, cols, axes)
        maps = dict(zip(self.trunk.names, tops, strict=True))  # float32 NHWC at 16x the token grid
        coords = maps["points"]
        if self.refiner is not None:
            from . import mlx_refine  # noqa: PLC0415

            uv0 = np.stack(np.meshgrid(*axes[0], indexing="xy"), -1)  # [rows, cols, 2]
            enc = mx.concatenate([feat.astype(mx.float32), mx.broadcast_to(mx.array(uv0), (b, rows, cols, 2))], -1)
            coords = mlx_refine.refine(self.refiner, coords, enc, REFINE_STEPS, DEPTH_RES)
        chans = [coords, maps["mask"]] + ([maps["normal"]] if p.normals else [])
        full = mlx_bilinear.resize_pixels(mx.concatenate(chans, -1), (h, w))
        mx.eval(full, scale)
        return finish(np.asarray(full), np.array(scale), (h, w), intrinsics, normals=p.normals)  # a view: read only


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
