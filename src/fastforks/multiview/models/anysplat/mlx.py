"""AnySplat on Apple MLX: `mlx_net` (the network in MLX operations) on NumPy arrays, in and out.

The host steps are `model.py`'s in NumPy float32 with torch's CPU arithmetic: the antialiased bicubic resize to the
network size and the bilinear resize back (both bit for bit, `shared.mlx_resize`), the cameras from the pose encoding,
the unprojection of the depth, upstream's voxel fusion and its Gaussian activations.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from fastforks.multiview import _splat
from fastforks.multiview._mlx import UnposedRunner, evaluated, invert, matmul32, quaternion_matrices, upsample

from .params import GS_DIM, SH, SH_DEGREE, Params, network_size

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from fastforks._core.mlx import mx
    from fastforks.multiview._runner import Context

_SOFTPLUS_LINEAR = 20  # fixed: torch's softplus threshold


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


def unproject(depth: np.ndarray, c2w: np.ndarray, k: np.ndarray) -> np.ndarray:
    """`model.unproject` in NumPy: depth `[V, H, W]`, camera-to-world `[V, 4, 4]`, K -> `[V, H, W, 3]`."""
    s, h, w = depth.shape
    u = np.arange(w, dtype=np.float32)[None, None, :]
    v = np.arange(h, dtype=np.float32)[None, :, None]
    fu, fv, cu, cv = (k[:, i, j, None, None] for i, j in ((0, 0), (1, 1), (0, 2), (1, 2)))
    cam = np.stack(((u - cu) * depth / fu, (v - cv) * depth / fv, depth), -1)
    world = matmul32(cam.reshape(s, h * w, 3), c2w[:, :3, :3].swapaxes(1, 2)).reshape(s, h, w, 3)
    return world + c2w[:, None, None, :3, 3]


def voxels(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Voxel indices `[N, 3]` -> `(inv, order)`: each point's voxel and a permutation that groups the points by voxel.

    The voxels are numbered in the sorted order of the distinct rows, as `torch.unique(dim=0)` returns them.
    """
    low = points.min(0)
    spans = [int(n) + 1 for n in points.max(0).astype(np.int64) - low]
    if math.prod(spans) < 2**63:  # one integer per voxel, in the rows' order: sorts several times faster
        key = points.astype(np.int64) - low
        key = (key[:, 0] * spans[1] + key[:, 1]) * spans[2] + key[:, 2]
        order = np.argsort(key)
        step = np.diff(key[order]) != 0
    else:
        order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))
        step = (np.diff(points[order], axis=0) != 0).any(1)
    rank = np.concatenate(([0], np.cumsum(step)))
    inv = np.empty(len(points), np.intp)
    inv[order] = rank
    return inv, order


def voxelize(pts: np.ndarray, feats: np.ndarray, conf: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """`model.voxelize` in NumPy: one point and feature row per voxel (softmax of `conf`), voxels in sorted order.

    The sums run in float32 in the order of the points, as torch's `index_add_` on the CPU.
    """
    inv, order = voxels(np.rint(pts / np.float32(size)).astype(np.int32))
    starts = np.flatnonzero(np.diff(inv[order], prepend=-1))
    e = np.exp(conf - np.maximum.reduceat(conf[order], starts)[inv])

    def summed(x: np.ndarray, out: np.ndarray) -> np.ndarray:
        np.add.at(out, inv, x)
        return out

    wt = e / (summed(e, np.zeros(len(starts), np.float32)) + np.float32(1e-6))[inv]

    def fused(x: np.ndarray) -> np.ndarray:
        columns = np.asfortranarray(x)  # contiguous columns: `np.add.at` is several times faster on them
        out = np.zeros((len(starts), x.shape[1]), np.float32, order="F")
        for c in range(x.shape[1]):
            summed(columns[:, c] * wt, out[:, c])
        return np.ascontiguousarray(out)

    return fused(pts), fused(feats)


def gaussians(raw: np.ndarray, pts: np.ndarray, voxel_size: float) -> dict[str, np.ndarray]:
    """`model.gaussians` in NumPy: per-pixel raw `[N, GS_DIM + 1]` + points `[N, 3]` -> the `gaussians/*` fields."""
    feats, conf = raw[:, :GS_DIM], raw[:, GS_DIM]
    if voxel_size > 0:
        pts, feats = voxelize(pts, feats, conf, voxel_size)
    scales, rot, sh = feats[:, 1:4], feats[:, 4:8], feats[:, 8:]
    rot = rot / (np.sqrt((rot * rot).sum(-1, keepdims=True)) + np.float32(1e-8))
    softplus = np.log1p(np.exp(np.minimum(scales, np.float32(_SOFTPLUS_LINEAR))))
    softplus = np.where(scales > _SOFTPLUS_LINEAR, scales, softplus)
    mask = np.array(
        [1.0] + [0.1 * 0.25**deg for deg in range(1, SH_DEGREE + 1) for _ in range(2 * deg + 1)], np.float32
    )
    return {
        "gaussians/means": np.ascontiguousarray(pts),
        "gaussians/scales": np.minimum(np.float32(0.001) * softplus, np.float32(0.3)),
        "gaussians/rotations": np.roll(rot, 1, -1),
        "gaussians/harmonics": sh.reshape(-1, 3, SH) * mask,
        "gaussians/opacities": _splat.sigmoid(feats[:, 0]),
    }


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

        (hn, wn), (h0, w0) = net_hw, image_hw
        pred = self.mlx(x)
        ext, k = cameras(np.array(evaluated(pred["pose_enc"])), net_hw)
        w2c = world_to_camera(ext)
        c2w = invert(w2c)
        depth = np.array(evaluated(pred["depth"]))[..., 0]
        pts = unproject(depth, c2w, k)
        ki = k.copy()
        ki[:, 0] *= np.float32(w0 / wn)
        ki[:, 1] *= np.float32(h0 / hn)
        ki[:, :2, 2] -= np.float32(0.5)  # principal point at (W / 2, H / 2) in corner-origin pixels
        confidence = upsample(evaluated(pred["depth_conf"])[:, None], image_hw)[:, 0]
        raw = np.array(evaluated(pred["gs"]))
        return {
            "depth": upsample(mx.array(depth)[:, None], image_hw)[:, 0],
            "confidence": confidence,
            "world_points": upsample(mx.array(pts).transpose(0, 3, 1, 2), image_hw, channels_last=True),
            "intrinsics": ki,
            "cam_to_world": c2w,
        } | gaussians(raw.reshape(-1, raw.shape[-1]), pts.reshape(-1, 3), self.ctx.params.voxel_size)


RUNNERS = {"portable_mlx": MlxPortable}
