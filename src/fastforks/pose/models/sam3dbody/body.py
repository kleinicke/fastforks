"""From SAM 3D Body's pose tokens to MHR parameters, a posed body and its projection into the image.

The head predicts 519 numbers as offsets to a learned initial estimate: a 6D global rotation, 260 continuous body pose
values (6D per 3-axis joint, sine / cosine per 1-axis joint, 6 translations), 45 shape and 28 scale components, 54 hand
PCA values per hand and 72 face values (not used by the release). `Rig` turns them into the 204 MHR parameters,
poses `mhr.MHR` and reads the 70 keypoints off the mesh; `project` puts them into the image through a pinhole camera.

Rotations follow the reference's conventions: `"ZYX"` angles `(a, b, c)` are `Rz(a) Ry(b) Rx(c)`, `"xyz"` angles
are `Rz(c) Ry(b) Rx(a)`, `"XZY"` angles are `Rx(a) Rz(b) Ry(c)`. Metres; the camera looks along +z, y down.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from .mhr import MHR
    from .net import PoseHead

BODY_CONT = 260  # fixed: MHR continuous body pose
HAND_CONT = 54  # fixed: MHR hand PCA components per hand
SHAPE, SCALE, FACE = 45, 28, 72  # fixed: MHR parameter counts
KEYPOINTS = 70  # fixed: MHR70, the first of the mapping's 308 points
RIGHT_HAND = slice(21, 42)  # fixed: MHR70 keypoints of the right hand, its wrist (41) last
WRIST_LIMITS = ((-2.2, 1.0), (-2.2, 1.5), (-1.2, 1.5))  # fixed: x, z, y radians (reference)

# fixed: MHR's layout of the 133 body pose parameters and of their continuous form
_TRIPLES = (
    (0, 2, 4), (6, 8, 10), (12, 13, 14), (15, 16, 17), (18, 19, 20), (21, 22, 23), (24, 25, 26), (27, 28, 29),
    (34, 35, 36), (37, 38, 39), (44, 45, 46), (53, 54, 55), (64, 65, 66), (85, 69, 73), (86, 70, 79), (87, 71, 82),
    (88, 72, 76), (91, 92, 93), (112, 96, 100), (113, 97, 106), (114, 98, 109), (115, 99, 103), (130, 131, 132),
)  # fmt: skip
_SINGLES = (
    1, 3, 5, 7, 9, 11, 30, 31, 32, 33, 40, 41, 42, 43, 47, 48, 49, 50, 51, 52, 56, 57, 58, 59, 60, 61, 62, 63, 67, 68,
    74, 75, 77, 78, 80, 81, 83, 84, 89, 90, 94, 95, 101, 102, 104, 105, 107, 108, 110, 111, 116, 117, 118, 119, 120,
    121, 122, 123,
)  # fmt: skip
_TRANSLATIONS = (124, 125, 126, 127, 128, 129)
_HAND_DOFS = (3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 2, 3, 1, 1)  # fixed: MHR hand joints in parameter order
_BODY_HAND = slice(62, 116)  # fixed: MHR hand entries of the body pose (the hand PCA drives them)
_JAW = slice(130, 133)
_AXES = 3  # fixed: joints with three degrees of freedom are 6D in the continuous form
_SINGULAR = 1e-6  # fixed: reference (gimbal lock threshold)


def _hand_layout() -> tuple[list[int], list[int], list[int], list[int]]:
    """(continuous indices of the 6D joints, their parameters, continuous indices of the pairs, their parameters)."""
    six, three, pairs, one = [], [], [], []
    cont = param = 0
    for k in _HAND_DOFS:
        if k == _AXES:
            six += range(cont, cont + 6)
            three += range(param, param + 3)
        else:
            pairs += range(cont, cont + 2 * k)
            one += range(param, param + k)
        cont += 2 * k
        param += k
    return six, three, pairs, one


_HAND_SIX, _HAND_THREE, _HAND_PAIRS, _HAND_ONE = _hand_layout()


def matrix_from_6d(x: torch.Tensor) -> torch.Tensor:
    """Rotation matrices of `[..., 6]` (two columns, Gram-Schmidt)."""
    a, b = x[..., :3], x[..., 3:]
    first = F.normalize(a, dim=-1)
    second = F.normalize(b - (first * b).sum(-1, keepdim=True) * first, dim=-1)
    return torch.stack((first, second, torch.linalg.cross(first, second)), -1)


def angles_zyx(m: torch.Tensor) -> torch.Tensor:
    """`"ZYX"` angles `(z, y, x)` of rotation matrices."""
    c = torch.hypot(m[..., 0, 0], m[..., 1, 0])
    return torch.stack(
        (
            torch.atan2(m[..., 1, 0], m[..., 0, 0]),
            torch.atan2(-m[..., 2, 0], c),
            torch.atan2(m[..., 2, 1], m[..., 2, 2]),
        ),
        -1,
    )


def angles_xzy(m: torch.Tensor) -> torch.Tensor:
    """`"XZY"` angles `(x, z, y)` of rotation matrices."""
    c = torch.hypot(m[..., 0, 0], m[..., 0, 2])
    return torch.stack(
        (
            torch.atan2(m[..., 2, 1], m[..., 1, 1]),
            torch.atan2(-m[..., 0, 1], c),
            torch.atan2(m[..., 0, 2], m[..., 0, 0]),
        ),
        -1,
    )


def _axis(angle: torch.Tensor, axis: int) -> torch.Tensor:
    """Rotations by `angle` about one coordinate axis."""
    c, s = angle.cos(), angle.sin()
    out = torch.zeros(*angle.shape, 3, 3, dtype=angle.dtype, device=angle.device)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    out[..., axis, axis] = 1
    out[..., i, i] = c
    out[..., j, j] = c
    out[..., j, i] = s
    out[..., i, j] = -s
    return out


def matrix_xyz(angles: torch.Tensor) -> torch.Tensor:
    """`"xyz"` (fixed axes) angles `(x, y, z)` -> `Rz Ry Rx`."""
    x, y, z = angles.unbind(-1)
    return _axis(z, 2) @ _axis(y, 1) @ _axis(x, 0)


def matrix_xzy(angles: torch.Tensor) -> torch.Tensor:
    """`"XZY"` angles `(x, z, y)` -> `Rx Rz Ry`."""
    x, z, y = angles.unbind(-1)
    return _axis(x, 0) @ _axis(z, 2) @ _axis(y, 1)


def angles_xyz(m: torch.Tensor) -> torch.Tensor:
    """`"xyz"` (fixed axes) angles `(x, y, z)` of rotation matrices."""
    return angles_zyx(m).flip(-1)


def matrix_from_quaternion(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices of unit `xyzw` quaternions (not normalised, as the reference)."""
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        (
            x * x - y * y - z * z + w * w, 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), -x * x + y * y - z * z + w * w, 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), -x * x - y * y + z * z + w * w,
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)  # fmt: skip


def euler_from_6d(x: torch.Tensor) -> torch.Tensor:
    """The angles `(x, y, z)` MHR's 3-axis joints take, of their 6D form `[..., 6]` (`Rz Ry Rx`)."""
    first = F.normalize(x[..., :3], dim=-1)
    third = F.normalize(torch.linalg.cross(first, x[..., 3:]), dim=-1)
    m = torch.stack((first, torch.linalg.cross(third, first), third), -1)
    sy = torch.hypot(m[..., 0, 0], m[..., 1, 0])
    singular = sy < _SINGULAR
    ex = torch.where(singular, torch.atan2(-m[..., 1, 2], m[..., 1, 1]), torch.atan2(m[..., 2, 1], m[..., 2, 2]))
    ez = torch.where(singular, 0.0, torch.atan2(m[..., 1, 0], m[..., 0, 0]))
    return torch.stack((ex, torch.atan2(-m[..., 2, 0], sy), ez), -1)


def body_parameters(cont: torch.Tensor) -> torch.Tensor:
    """The 133 body pose parameters of the continuous form `[B, 260]`."""
    b = cont.shape[0]
    split = 6 * len(_TRIPLES)
    pairs = cont[:, split : split + 2 * len(_SINGLES)].reshape(b, -1, 2)
    out = cont.new_zeros(b, 133)
    out[:, [i for t in _TRIPLES for i in t]] = euler_from_6d(cont[:, :split].reshape(b, -1, 6)).flatten(1)
    out[:, list(_SINGLES)] = torch.atan2(pairs[..., 0], pairs[..., 1])
    out[:, list(_TRANSLATIONS)] = cont[:, split + 2 * len(_SINGLES) :]
    return out


def hand_parameters(cont: torch.Tensor) -> torch.Tensor:
    """The 27 parameters of one hand from its continuous form `[B, 54]`."""
    b = cont.shape[0]
    pairs = cont[:, _HAND_PAIRS].reshape(b, -1, 2)
    out = cont.new_zeros(b, 27)
    out[:, _HAND_THREE] = euler_from_6d(cont[:, _HAND_SIX].reshape(b, -1, 6)).flatten(1)
    out[:, _HAND_ONE] = torch.atan2(pairs[..., 0], pairs[..., 1])
    return out


def fix_wrist(angles: torch.Tensor) -> torch.Tensor:
    """Of the two `"XZY"` solutions of a wrist `[..., 3]`, the one that violates the joint limits less."""
    x, z, y = angles.unbind(-1)

    def wrap(a: torch.Tensor) -> torch.Tensor:
        return torch.atan2(a.sin(), a.cos())

    other = torch.stack((wrap(x + math.pi), wrap(-(z + math.pi)), wrap(y + math.pi)), -1)
    low, high = angles.new_tensor(WRIST_LIMITS).unbind(-1)

    def violation(a: torch.Tensor) -> torch.Tensor:
        return ((low - a).clamp(min=0) ** 2 + (a - high).clamp(min=0) ** 2).sum(-1, keepdim=True)

    return torch.where(violation(other) < violation(angles), other, angles)


def angle_between(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Angle of the rotation taking `b` to `a`."""
    trace = (a * b).sum((-2, -1))
    return ((trace - 1) / 2).clamp(-1, 1).acos()


class Rig:
    """One pose head's tables with the body model: predictions -> parameters, mesh, keypoints."""

    def __init__(self, head: PoseHead, mhr: MHR, *, hand: bool) -> None:
        """`hand`: the hand branch, which poses a right hand alone and keeps only its keypoints."""
        self.head = head
        self.hand = hand
        self.mhr = mhr
        mapping = head.keypoint_mapping[:KEYPOINTS]
        vertices = mhr.base_shape.shape[0]
        used = mapping[:, :vertices].abs().sum(0).nonzero()[:, 0]
        # the keypoints touch a few hundred vertices; a read-out between decoder layers skins only those
        self.sparse = mhr.subset(used)
        self.sparse_mapping = torch.cat((mapping[:, used], mapping[:, vertices:]), 1)
        self.mapping = mapping

    def split(self, raw: torch.Tensor) -> dict[str, torch.Tensor]:
        """The named parts of a head output `[B, 519]` (initial estimate already added)."""
        rot6d, cont, shape, scale, hands, face = raw.split((6, BODY_CONT, SHAPE, SCALE, 2 * HAND_CONT, FACE), 1)
        body = body_parameters(cont)
        body[:, _BODY_HAND] = 0
        body[:, _JAW] = 0
        return {
            "pose_raw": torch.cat((rot6d, cont), 1),
            "global_rot": angles_zyx(matrix_from_6d(rot6d)),
            "body_pose": body,
            "shape": shape,
            "scale": scale,
            "hand": hands,
            "face": face * 0,
        }

    def pose(self, p: dict[str, torch.Tensor], *, mesh: bool = False) -> dict[str, torch.Tensor]:
        """Keypoints `[B, 70, 3]`, joint rotations and MHR parameters of `split`'s parts; `mesh` adds all vertices."""
        head = self.head
        rotation = p["global_rot"]
        translation = torch.zeros_like(rotation)
        if self.hand:  # the hand branch predicts the wrist; move the body model so that the wrist lands there
            rotation = angles_xyz(matrix_xyz(rotation) @ head.local_to_world_wrist)
            offset = head.right_wrist_coords - head.root_coords
            translation = -(matrix_xyz(rotation) @ offset + head.root_coords)
        full = torch.cat((translation * 10, rotation, p["body_pose"][:, :130]), 1)
        left, right = p["hand"].split(HAND_CONT, 1)
        for values, joints in ((left, head.hand_joint_idxs_left), (right, head.hand_joint_idxs_right)):
            full[:, joints] = hand_parameters(head.hand_pose_mean + values @ head.hand_pose_comps)
        model = torch.cat((full, head.scale_mean + p["scale"] @ head.scale_comps), 1)
        if self.hand:
            model[:, head.nonhand_param_idxs] = 0
        mhr, mapping = (self.mhr, self.mapping) if mesh else (self.sparse, self.sparse_mapping)
        vertices, state = mhr(p["shape"], model, p["face"])
        vertices, joints = vertices / 100, state[..., :3] / 100
        points = torch.cat((vertices, joints), 1)
        keypoints = mapping @ points
        if self.hand:
            keypoints = keypoints.clone()
            keypoints[:, : RIGHT_HAND.start] = 0
            keypoints[:, RIGHT_HAND.stop :] = 0
        flip = keypoints.new_tensor((1.0, -1.0, -1.0))  # MHR is y up, z towards the viewer
        out = {
            "keypoints_3d": keypoints * flip,
            "joint_rotations": matrix_from_quaternion(state[..., 3:7]),
            "model_params": model,
        }
        if mesh:
            out["vertices"] = vertices * flip
            out["joint_coords"] = joints * flip
        return out


def project(  # noqa: PLR0913, PLR0917 - the camera's inputs
    keypoints: torch.Tensor,
    camera: torch.Tensor,
    intrinsics: torch.Tensor,
    centre: torch.Tensor,
    size: torch.Tensor,
    affine: torch.Tensor,
    *,
    factor: float,
    crop: int,
) -> dict[str, torch.Tensor]:
    """The weak-perspective camera of a crop turned into a translation, and the keypoints projected with it.

    Args:
        keypoints: `[B, K, 3]` around the body model's origin.
        camera: Head output `(scale, x, y)` `[B, 3]`.
        intrinsics: `[B, 3, 3]` of the full image.
        centre: Crop centres `[B, 2]` in the image.
        size: Crop side lengths `[B]`.
        affine: Image -> crop `[B, 2, 3]`.
        factor: The branch's scale factor (hand crops are small).
        crop: Crop side in pixels.

    Returns:
        `translation` `[B, 3]`, `focal` `[B]`, `keypoints_2d` (image pixels), `keypoints_crop` (-0.5 .. 0.5) and
        `depth` `[B, K]`.
    """
    s, tx, ty = (camera * camera.new_tensor((-1.0, 1.0, -1.0))).unbind(-1)
    scaled = size * s * factor + 1e-8
    focal = intrinsics[:, 0, 0]
    principal = intrinsics[:, :2, 2]
    shift = 2 * (centre - principal) / scaled[:, None]
    translation = torch.stack((tx + shift[:, 0], ty + shift[:, 1], 2 * focal / scaled), -1)
    points = keypoints + translation[:, None]
    homogeneous = (points / points[..., 2:]) @ intrinsics.transpose(1, 2)
    pixels = homogeneous[..., :2]
    in_crop = torch.cat((pixels, torch.ones_like(pixels[..., :1])), -1) @ affine.transpose(1, 2)
    return {
        "translation": translation,
        "focal": focal,
        "keypoints_2d": pixels,
        "keypoints_crop": in_crop / crop - 0.5,
        "depth": points[..., 2],
    }
