"""AnySplat on Apple MLX: `mlx_net` (the network in MLX operations) on NumPy arrays, in and out.

The steps around the network are `model.py`'s with torch's CPU arithmetic: the antialiased bicubic resize to the
network size and the bilinear resize back (both bit for bit, `shared.mlx_resize`), the cameras from the pose encoding
(NumPy); the unprojection of the depth, upstream's voxel fusion and its Gaussian activations in `mlx_host`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.multiview._mlx import UnposedRunner, evaluated, invert, quaternion_matrices, upsample

from .params import Params, network_size

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from fastforks._core.mlx import mx
    from fastforks.multiview._runner import Context


def cameras(pose: np.ndarray, net_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """`net.utils.pose_enc.pose_encoding_to_extri_intri` in NumPy: `[V, 9]` -> `[R | t]` `[V, 3, 4]`, K `[V, 3, 3]`."""
    hn, wn = net_hw
    intrinsics = np.zeros((len(pose), 3, 3), np.float32)
    intrinsics[:, 0, 0] = np.float32(wn / 2) / (np.tan(pose[:, 8] / np.float32(2)) + np.float32(1e-3))
    intrinsics[:, 1, 1] = np.float32(hn / 2) / (np.tan(pose[:, 7] / np.float32(2)) + np.float32(1e-3))
    intrinsics[:, 0, 2], intrinsics[:, 1, 2], intrinsics[:, 2, 2] = wn / 2, hn / 2, 1.0
    return np.concatenate((quaternion_matrices(pose[:, 3:7]), pose[:, :3, None]), -1), intrinsics


def world_to_camera(ext: np.ndarray) -> np.ndarray:
    """`[R | t]` `[V, 3, 4]` -> `[V, 4, 4]`."""
    w2c = np.tile(np.eye(4, dtype=np.float32), (len(ext), 1, 1))
    w2c[:, :3] = ext
    return w2c


class MlxPortable(UnposedRunner):
    """AnySplat written in MLX operations (`mlx_net`); the unprojection and Gaussian decode stay on the host (fp32)."""

    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def strip(sd: Mapping[str, Any]) -> dict[str, Any]:
            return {k.removeprefix("encoder."): v for k, v in sd.items()}

        super().__init__(ctx, mlx_net, mlx_net.MlxAnySplat, strip)

    def size(self, h: int, w: int) -> tuple[int, int]:
        """The network size for `h x w` images."""
        return network_size(h, w, self.ctx.params.long_side)

    def maps(self, x: mx.array, net_hw: tuple[int, int], image_hw: tuple[int, int]) -> dict[str, np.ndarray]:
        """Depth, points and cameras of every view at `image_hw`, and the scene's Gaussians."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        from .mlx_host import gaussians, unproject  # noqa: PLC0415 - imports mlx

        (hn, wn), (h0, w0) = net_hw, image_hw
        pred = self.mlx(x)
        ext, k = cameras(np.array(evaluated(pred["pose_enc"])), net_hw)
        w2c = world_to_camera(ext)
        c2w = invert(w2c)
        depth = np.array(evaluated(pred["depth"]))[..., 0]
        pts = unproject(depth, c2w, k)
        mx.eval(pts)
        ki = k.copy()
        ki[:, 0] *= np.float32(w0 / wn)
        ki[:, 1] *= np.float32(h0 / hn)
        ki[:, :2, 2] -= np.float32(0.5)  # principal point at (W / 2, H / 2) in corner-origin pixels
        confidence = upsample(evaluated(pred["depth_conf"])[:, None], image_hw)[:, 0]
        raw = evaluated(pred["gs"])
        return {
            "depth": upsample(mx.array(depth)[:, None], image_hw)[:, 0],
            "confidence": confidence,
            "world_points": upsample(pts.transpose(0, 3, 1, 2), image_hw, channels_last=True),
            "intrinsics": ki,
            "cam_to_world": c2w,
        } | gaussians(raw.reshape(-1, raw.shape[-1]), pts.reshape(-1, 3), self.ctx.params.voxel_size)


RUNNERS = {"portable_mlx": MlxPortable}
