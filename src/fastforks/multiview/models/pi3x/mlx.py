"""Pi3X on Apple MLX: `mlx_net` between the shared host steps of `multiview._mlx`; NumPy in and out (RGB views only)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.multiview._mlx import UnposedRunner, evaluated, invert, upsample
from fastforks.shared.pi3.resize import network_size

from .params import Params

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.multiview._runner import Context


def intrinsics(points: np.ndarray, height: int, width: int) -> np.ndarray:
    """Pixel intrinsics `[V, 3, 3]` of the images from the local points `[V, hn, wn, 3]`: `model._camera_intrinsics`.

    Each focal length is fitted to the predicted rays with a centred principal point (upstream `example_mm`).
    """
    p = points.astype(np.float32)
    rays = p / np.maximum(np.sqrt((p * p).sum(-1, keepdims=True)), np.float32(1e-12))
    hn, wn = rays.shape[1:3]
    z = np.abs(rays[..., 2]) + np.float32(1e-10)
    x, y = rays[..., 0] / z, rays[..., 1] / z
    col = np.arange(wn, dtype=np.float32) - np.float32((wn - 1) / 2)
    row = (np.arange(hn, dtype=np.float32) - np.float32((hn - 1) / 2))[:, None]
    fx = (x * col).sum((-2, -1)) / np.square(x).sum((-2, -1))
    fy = (y * row).sum((-2, -1)) / np.square(y).sum((-2, -1))
    k = np.zeros((len(rays), 3, 3), np.float32)
    k[:, 0, 0], k[:, 1, 1] = fx * np.float32(width / wn), fy * np.float32(height / hn)
    k[:, 0, 2], k[:, 1, 2], k[:, 2, 2] = (width - 1) / 2, (height - 1) / 2, 1
    return k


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
            "intrinsics": intrinsics(np.array(local), *image_hw),
            "cam_to_world": to0 @ c2w,
        }


RUNNERS = {"portable_mlx": MlxPortable}
