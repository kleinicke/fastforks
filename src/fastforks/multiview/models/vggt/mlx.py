"""VGGT on Apple MLX: `mlx_net` between the shared host steps of `multiview._mlx`; NumPy in and out."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.multiview._mlx import UnposedRunner, cameras, evaluated, invert, upsample

from .params import Params, network_size

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.multiview._runner import Context


class MlxPortable(UnposedRunner):
    """VGGT written in MLX operations (`mlx_net`) from the checkpoint's tensors."""

    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        super().__init__(ctx, mlx_net, mlx_net.MlxVggt)

    def size(self, h: int, w: int) -> tuple[int, int]:
        """The network size for `h x w` images."""
        return network_size(h, w, self.ctx.params.long_side)

    def maps(self, x: mx.array, net_hw: tuple[int, int], image_hw: tuple[int, int]) -> dict[str, np.ndarray]:
        """Network images -> depth, points, confidences and cameras (VGGT's pose encoding is world-to-camera)."""
        pred = self.mlx(x)
        rt, intrinsics = cameras(np.array(evaluated(pred["pose_enc"])), net_hw, image_hw)
        return {
            "depth": upsample(evaluated(pred["depth"]).transpose(0, 3, 1, 2), image_hw)[:, 0],
            "confidence": upsample(evaluated(pred["depth_conf"])[:, None], image_hw)[:, 0],
            "world_points": upsample(
                evaluated(pred["world_points"]).transpose(0, 3, 1, 2), image_hw, channels_last=True
            ),
            "points_confidence": upsample(evaluated(pred["world_points_conf"])[:, None], image_hw)[:, 0],
            "intrinsics": intrinsics,
            "cam_to_world": invert(rt),
        }


RUNNERS = {"portable_mlx": MlxPortable}
