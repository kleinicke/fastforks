"""PatchmatchNet on Apple MLX: `mlx_net` (network and Metal kernels) on NumPy arrays, in and out."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.multiview._mlx import host_maps, view_order
from fastforks.multiview._runner import Runner

from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.multiview._runner import Context


class MlxPortable(Runner):
    """The network written in MLX operations and Metal kernels (`mlx_net`) from the checkpoint's tensors."""

    arrays = "numpy"
    intrinsics = "required"
    cam_to_world = "required"
    depth_range = "required"
    per_view = False
    min_views = 2
    batch = None
    Params = Params
    dtypes = ("float32", "float16")
    CACHE_MB: ClassVar[dict[str, int]] = {"*": 256}  # the buffer cache this mode asks for, by variant ('*': all)

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda sd: mlx_net.MlxPatchmatchNet(sd, ctx.dtype),
            real=lambda: ctx.state_dict(key="model"),
            skeleton=lambda: ctx.state_dict(key="model"),  # a ~1 MB checkpoint (shapes only are used)
            sources=mlx_net.SOURCES,
        )
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def scene(  # ty: ignore[invalid-method-override] - an array runner
        self,
        images: np.ndarray,
        intrinsics: np.ndarray | None,
        cam_to_world: np.ndarray | None,
        depth_range: np.ndarray | None,
    ) -> Callable[[np.ndarray | None], dict[str, np.ndarray]]:
        """See `Runner.scene`: the features of every view once, the PatchMatch stages per reference."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        if intrinsics is None or cam_to_world is None or depth_range is None:  # the core checks required inputs
            msg = "PatchmatchNet needs intrinsics, cam_to_world and depth_range"
            raise ValueError(msg)
        predict = self.mlx.scene(
            mx.array(images),
            intrinsics.astype(np.float64),
            cam_to_world.astype(np.float64),
            depth_range.astype(np.float32),
        )
        return lambda order: host_maps(predict(view_order(order)))

    def __call__(  # ty: ignore[invalid-method-override] - an array runner
        self,
        images: np.ndarray,
        intrinsics: np.ndarray | None,
        cam_to_world: np.ndarray | None,
        depth_range: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        """Depth and confidence of `images[0]` from the other views."""
        return self.scene(images, intrinsics, cam_to_world, depth_range)(None)


RUNNERS = {"portable_mlx": MlxPortable}
