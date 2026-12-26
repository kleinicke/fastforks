# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Camera helpers: pixel rays, the camera head's pose encoding, and
rigid-transform inversion."""

from __future__ import annotations

import math

import torch


def quat_to_mat(quaternions: torch.Tensor) -> torch.Tensor:
    """Rotation matrices ``(..., 3, 3)`` of quaternions ``(..., 4)`` in (x, y,
    z, w) order (not necessarily normalized)."""
    i, j, k, r = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    matrix = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return matrix.reshape(quaternions.shape[:-1] + (3, 3))


def encoding_to_camera(
    pose_encoding: torch.Tensor,
    image_size_hw: tuple[int, int],
    build_intrinsics: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Decode the camera head's ``(B, V, 9)`` pose encoding into extrinsics and
    intrinsics.

    The encoding is translation (3), quaternion (4, x y z w) and vertical /
    horizontal field of view (2, radians) of the camera-from-world transform
    (OpenCV axes). Returns ``(B, V, 3, 4)`` camera-from-world extrinsics and,
    with ``build_intrinsics``, ``(B, V, 3, 3)`` zero-skew pinhole intrinsics at
    the legacy principal point ``(W/2, H/2)``. Both outputs use the encoding's
    dtype. Inputs must be finite, with nonzero quaternions and FoVs in (0, pi).
    """
    if pose_encoding.ndim != 3 or pose_encoding.shape[-1] != 9:
        raise ValueError(
            "expected a (B, V, 9) VGGT translation/XYZW/FoV encoding"
        )
    if not pose_encoding.is_floating_point():
        raise ValueError("pose encoding must be floating point")
    translation = pose_encoding[..., :3]
    quaternion = pose_encoding[..., 3:7]
    fov = pose_encoding[..., 7:9]
    norm_sq = quaternion.square().sum(dim=-1)
    valid = (
        torch.isfinite(pose_encoding).all()
        & (torch.isfinite(norm_sq) & (norm_sq > 0)).all()
        & ((fov > 0) & (fov < math.pi)).all()
    )
    if torch.compiler.is_compiling():  # FastForks: preserve the numerical check inside the exported graph.
        torch._assert_async(valid, "invalid pose encoding")
    elif not valid:
        raise ValueError(
            "expected finite poses, nonzero quaternions, and FoV in (0, pi)"
        )
    fov_h, fov_w = fov.unbind(-1)
    extrinsics = torch.cat(
        [quat_to_mat(quaternion), translation[..., None]], dim=-1
    )

    intrinsics = None
    if build_intrinsics:
        height, width = image_size_hw
        if height <= 0 or width <= 0:
            raise ValueError("image size must be positive")
        fy = (height / 2.0) / torch.tan(fov_h / 2.0)
        fx = (width / 2.0) / torch.tan(fov_w / 2.0)
        intrinsics = pose_encoding.new_zeros((*pose_encoding.shape[:2], 3, 3))
        intrinsics[..., 0, 0] = fx
        intrinsics[..., 1, 1] = fy
        intrinsics[..., 0, 2] = width / 2
        intrinsics[..., 1, 2] = height / 2
        intrinsics[..., 2, 2] = 1.0
    return extrinsics, intrinsics
