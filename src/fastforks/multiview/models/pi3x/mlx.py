"""Pi3X on Apple MLX: `mlx_net` between the shared host steps of `multiview._mlx`; NumPy in and out (RGB views only)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.multiview._mlx import UnposedRunner, evaluated, fitted_intrinsics, invert, upsample
from fastforks.shared.pi3.resize import network_size

from .params import Params

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.multiview._runner import Context


class MlxPortable(UnposedRunner):
    """Pi3X written in MLX operations (`mlx_net`) from the checkpoint's tensors; camera and depth priors are unused."""

    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        super().__init__(ctx, mlx_net, mlx_net.MlxPi3X)

    def size(self, h: int, w: int) -> tuple[int, int]:
        """The network size for `h x w` images."""
        return network_size(h, w, self.ctx.params.pixel_limit)

    def maps(self, x: mx.array, net_hw: tuple[int, int], image_hw: tuple[int, int]) -> dict[str, np.ndarray]:  # noqa: ARG002
        """Network images -> depth, points, confidence, intrinsics and poses, in the frame of view 0."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        pred = self.mlx(x, self.ctx.params.head_chunk_size)

        def up(v: mx.array, *, channels_last: bool = False) -> np.ndarray:  # [V, h, w, C] -> [V, C, *image_hw]
            return upsample(v.transpose(0, 3, 1, 2), image_hw, channels_last=channels_last)

        c2w = np.array(evaluated(pred["camera_poses"]))
        to0 = invert(c2w[:1])[0]  # world -> camera 0
        points = np.array(evaluated(pred["points"])) @ to0[:3, :3].T + to0[:3, 3]
        logit = up(evaluated(pred["conf"]))[:, 0]
        local = evaluated(pred["local_points"])
        return {
            "depth": up(local[..., 2:])[:, 0],
            "confidence": np.float32(1) / (np.float32(1) + np.exp(-logit)),
            "world_points": up(mx.array(points), channels_last=True),
            "intrinsics": fitted_intrinsics(np.array(local), *image_hw),
            "cam_to_world": to0 @ c2w,
        }


RUNNERS = {"portable_mlx": MlxPortable}
