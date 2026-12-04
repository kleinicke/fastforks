"""LingBot-Map on Apple MLX: `mlx_net` between the shared host steps of `multiview._mlx`; NumPy in and out."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.multiview._mlx import UnposedRunner, cameras, evaluated, upsample
from fastforks.multiview.models.vggt.params import network_size

from .params import Params

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.multiview._runner import Context


class MlxPortable(UnposedRunner):
    """LingBot-Map written in MLX operations (`mlx_net`) from the checkpoint's tensors."""

    Params = Params
    max_views = 1024  # upstream 3D RoPE table length

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        super().__init__(ctx, mlx_net, mlx_net.MlxLingbotMap)

    def size(self, h: int, w: int) -> tuple[int, int]:
        """The network size for `h x w` images."""
        return network_size(h, w, self.ctx.params.long_side)

    def maps(self, x: mx.array, net_hw: tuple[int, int], image_hw: tuple[int, int]) -> dict[str, np.ndarray]:
        """Network images -> depth, confidence and cameras (the pose encoding is camera-to-world, unlike VGGT's)."""
        params = self.ctx.params
        pose, depth, conf = self.mlx(x, params.scale_frames, params.window)
        c2w, intrinsics = cameras(np.array(evaluated(pose)), net_hw, image_hw)
        return {
            "depth": upsample(evaluated(depth)[:, None], image_hw)[:, 0],
            "confidence": upsample(evaluated(conf)[:, None], image_hw)[:, 0],
            "intrinsics": intrinsics,
            "cam_to_world": c2w,
        }


RUNNERS = {"portable_mlx": MlxPortable}
