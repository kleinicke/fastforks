"""Posing a SOMA skeleton in NumPy: bone scales, forward kinematics and the procedural twist joints.

Adapted from `py-soma-x` 0.3.3 (`NVlabs/SOMA-X`, Apache-2.0, NVIDIA CORPORATION & AFFILIATES): `body/soma.py`,
`procedural_transforms.py` and `geometry/transforms.py`. Changed: NumPy; rotations are matrices only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .soma_fit import forward_kinematics, rigid
from .soma_rig import quaternion, standard, to_local

if TYPE_CHECKING:
    from .soma_rig import Rig

_ROOT = 1  # fixed: the joint that carries the translation


class Posed(NamedTuple):
    """A posed skeleton per person.

    `rotations` `[B, 78, 3, 3]` are relative to the bind pose (the correctives' input), `joints` `[B, 77, 3]` the
    public joints in metres and `world` `[B, 110, 4, 4]` all joints' transforms.
    """

    rotations: np.ndarray
    joints: np.ndarray
    world: np.ndarray


def _multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The Hamilton product of quaternions x, y, z, w."""
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    vector = aw * bv + bw * av + np.cross(av, bv)
    return np.concatenate((vector, aw * bw - (av * bv).sum(-1, keepdims=True)), -1)


def _conjugate(q: np.ndarray) -> np.ndarray:
    return q * np.array((-1, -1, -1, 1), q.dtype)


def _angle_x(q: np.ndarray) -> np.ndarray:
    """The twist about x of quaternions `[..., 4]`, in radians."""
    q = standard(q)
    half = standard(q + np.array((0, 0, 0, 1), q.dtype))
    return 4 * np.arctan2(half[..., 0], half[..., 3])


def twist_rotations(rig: Rig, world: np.ndarray) -> np.ndarray:
    """The twist joints' local rotations `[B, 32, 3, 3]` from the public joints' world rotations `[B, 78, 3, 3]`."""
    t = rig.twist
    q = quaternion(world)

    def segment(joints: np.ndarray) -> np.ndarray:
        return standard(_multiply(_multiply(q[:, joints], _conjugate(t.bind[joints])), t.align))

    start, end, parent = segment(t.start), segment(t.end), segment(t.parent)
    values = np.zeros(world.shape[:2], np.float32)
    values[:, t.end] = _angle_x(standard(_multiply(_conjugate(start), end)))
    inherited = _angle_x(standard(_multiply(_conjugate(parent), start)))
    values[:, t.start[t.reverse]] = inherited[:, t.reverse]
    angle = (values @ t.matrix.T) * t.signs
    cos, sin = np.cos(angle), np.sin(angle)
    out = np.zeros((*angle.shape, 3, 3), np.float32)
    out[..., 0, 0] = 1
    out[..., 1, 1] = out[..., 2, 2] = cos
    out[..., 2, 1] = sin
    out[..., 1, 2] = -sin
    return out


def pose(rig: Rig, bind: np.ndarray, rotations: np.ndarray, scales: np.ndarray, translation: np.ndarray) -> Posed:
    """Pose bind skeletons `[B, 110, 4, 4]`.

    `rotations` `[B, 77, 3, 3]` are the public joints' local rotations relative to the reference pose (the root's
    orientation first), `scales` `[B, 60]` the bone scales and `translation` `[B, 3]` the root's position in metres.
    """
    batch, parents = len(bind), rig.public_parents
    identity = np.broadcast_to(np.eye(3, dtype=np.float32), (batch, 1, 3, 3))
    full_rotations = np.concatenate((identity, np.asarray(rotations, np.float32)), 1)
    absolute = np.swapaxes(rig.orient[parents], 1, 2) @ full_rotations @ rig.orient
    full = np.ones((batch, len(parents)), np.float32)
    full[:, rig.scale_joints] = scales
    target = full[:, rig.to_public]
    twist = rig.twist
    per_segment = len(twist.joints) // len(twist.end)
    target[:, twist.joints] = full[:, np.repeat(twist.end, per_segment)]
    local = to_local(bind, rig.parents)
    public_local = to_local(bind[:, rig.public], parents)[:, :, :3, 3] * full[..., None]
    public_local[:, _ROOT] = translation
    public = forward_kinematics(rigid(absolute, public_local), parents)
    world = np.repeat(np.eye(4, dtype=np.float32)[None, None], batch, 0).repeat(len(rig.parents), 1)
    world[:, rig.public] = public
    turned = local[:, twist.joints, :3, :3] @ twist_rotations(rig, public[:, :, :3, :3])
    offsets = local[:, twist.joints][:, :, :3, 3] * target[:, twist.joints, None]
    world[:, twist.joints] = world[:, twist.parents] @ rigid(turned, offsets)
    return Posed(absolute, public[:, 1:, :3, 3], world)
