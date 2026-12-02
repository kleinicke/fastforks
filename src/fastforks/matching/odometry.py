"""RGB-D visual odometry: a keypoint matcher, depth lookup and the GPU P3P pose solver chained over keyframes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks.matching.absolute_pose import estimate_absolute_pose

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from fastforks.matching._api import MatchingModel
else:
    torch = lazy("torch")
__all__ = ["Trajectory", "visual_odometry"]

_MIN_MATCHES = 8


@dataclass(frozen=True)
class Trajectory:
    """Camera trajectory of `visual_odometry`.

    Attributes:
        poses: `[N, 4, 4]` float64 camera -> world transforms; frame 0 is the identity.
        inliers: `[N]` int64 inlier matches of the pose of every frame against its keyframe (0 for frame 0 and lost
            frames).
        keyframes: `[N]` bool, the frames that served as reference for later ones.
        lost: `[N]` bool, frames that could not be tracked (their pose repeats the last motion).
    """

    poses: torch.Tensor
    inliers: torch.Tensor
    keyframes: torch.Tensor
    lost: torch.Tensor

    __repr__ = short_repr

    @property
    def positions(self) -> torch.Tensor:
        """`[N, 3]` camera centres in the world frame."""
        return self.poses[:, :3, 3]


def _lookup(depth: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """Depth at (rounded) pixel positions `xy` `[K, 2]`, 0 outside the image."""
    h, w = depth.shape
    ix, iy = xy[:, 0].round().long(), xy[:, 1].round().long()
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    z = depth[iy.clamp(0, h - 1), ix.clamp(0, w - 1)]
    return torch.where(inside, z, torch.zeros_like(z))


def _inverse(m: torch.Tensor) -> torch.Tensor:
    out = torch.eye(4, dtype=m.dtype, device=m.device)
    out[:3, :3] = m[:3, :3].T
    out[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return out


def visual_odometry(  # noqa: PLR0913 - the frames, the camera and the tracking options
    model: MatchingModel,
    images: Sequence[object],
    depths: Sequence[object],
    intrinsics: torch.Tensor,
    *,
    threshold: float = 1.0,
    max_depth: float = 5.0,
    min_inliers: int = 60,
    max_motion: tuple[float, float] = (0.25, 0.4),
) -> Trajectory:
    """Camera poses of an RGB-D sequence by matching every frame to a keyframe and solving P3P RANSAC.

    ```python
    model = matching.load("aliked-lightglue")
    traj = matching.visual_odometry(model, rgb_frames, depth_frames, K)  # depth in metres, frames undistorted
    traj.poses  # [N, 4, 4] camera -> world, metric scale from the depth
    ```

    Every frame is matched to the current keyframe, the matched keyframe keypoints are lifted to 3D with its depth,
    and the pose of the frame comes from `estimate_absolute_pose` (the CUDA kernels where they load). The previous
    frame becomes the next keyframe when the frame has fewer than `min_inliers` inliers, or its motion from the
    keyframe exceeds `max_motion` (metres, radians), so error accumulates per keyframe instead of per frame.

    Args:
        model: A sparse matcher (`matching.load("aliked-lightglue")`, ...).
        images: `N` frames as the matcher takes them (paths, arrays, tensors), already undistorted.
        depths: `N` depth maps in metres, `[H, W]` (tensor or array) in the frame of the matching image size; 0 or
            non-finite marks a missing value.
        intrinsics: `[3, 3]` pinhole matrix of the frames.
        threshold: Inlier threshold of the pose in pixels.
        max_depth: Keypoints deeper than this (metres) are not used (noisy depth).
        min_inliers: Fewer inliers than this make a new keyframe.
        max_motion: `(translation, rotation)` from the keyframe (metres, radians) that makes a new keyframe.

    Returns:
        The `Trajectory`.

    Raises:
        InputError: Fewer than two frames, a different number of images and depths, or a depth that is not 2D.
    """
    n = len(images)
    if n < 2 or len(depths) != n:  # noqa: PLR2004
        msg = f"need at least two frames and one depth map per frame, got {n} images and {len(depths)} depths"
        raise InputError(msg)
    device = model.device
    k = torch.as_tensor(intrinsics, dtype=torch.float32, device=device)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    dep = [torch.as_tensor(d).to(device=device, dtype=torch.float32) for d in depths]
    if any(d.dim() != 2 for d in dep):  # noqa: PLR2004
        msg = "every depth map must be [H, W]"
        raise InputError(msg)
    poses = torch.eye(4, dtype=torch.float64, device=device).repeat(n, 1, 1)
    inl = torch.zeros(n, dtype=torch.int64, device=device)
    key = torch.zeros(n, dtype=torch.bool, device=device)
    lost = torch.zeros(n, dtype=torch.bool, device=device)
    key[0] = True
    ref, ref_pose = 0, poses[0]  # keyframe index and its camera -> world pose
    velocity = torch.eye(4, dtype=torch.float64, device=device)

    def track(r: int, j: int) -> tuple[torch.Tensor | None, int]:
        """Pose of frame `j` relative to keyframe `r` (x_j = T x_r) and its inlier count."""
        res = model(images[r], images[j])  # ty: ignore[invalid-argument-type]
        p1, p2 = res.matches()  # ty: ignore[unresolved-attribute]
        z = _lookup(dep[r], p1)
        ok = torch.isfinite(z) & (z > 0) & (z < max_depth)
        if int(ok.sum()) < _MIN_MATCHES:
            return None, 0
        p1, p2, z = p1[ok], p2[ok], z[ok]
        pts = torch.stack([(p1[:, 0] - cx) / fx * z, (p1[:, 1] - cy) / fy * z, z], 1)
        pose = estimate_absolute_pose(p2, pts, k, threshold=threshold)
        count = int(pose.inliers.sum())
        if not bool(pose.ok) or count < _MIN_MATCHES:
            return None, count
        t = torch.eye(4, dtype=torch.float64, device=device)
        t[:3, :3], t[:3, 3] = pose.R.double(), pose.t.double()
        return t, count

    for j in range(1, n):
        rel, count = track(ref, j)
        far = rel is not None and _far(rel, max_motion)
        if (rel is None or count < min_inliers or far) and ref != j - 1:
            ref, ref_pose = j - 1, poses[j - 1]
            key[ref] = True
            rel, count = track(ref, j)
        if rel is None:  # lost: repeat the last motion from the previous frame
            lost[j] = True
            poses[j] = poses[j - 1] @ velocity
            continue
        poses[j] = ref_pose @ _inverse(rel)
        inl[j] = count
        velocity = _inverse(poses[j - 1]) @ poses[j]
    return Trajectory(poses.cpu(), inl.cpu(), key.cpu(), lost.cpu())


def _far(t: torch.Tensor, limit: tuple[float, float]) -> bool:
    """Whether the transform `t` moves more than `limit` (metres, radians)."""
    cos = ((t[:3, :3].trace() - 1) / 2).clamp(-1, 1)
    return bool(t[:3, 3].norm() > limit[0] or torch.acos(cos) > limit[1])
