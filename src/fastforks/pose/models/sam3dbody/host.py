"""`body` and `mhr` in NumPy: the rig and the MHR body model of the MLX runner (no torch).

The same computation, float32 with the skeleton composed in float64. Skinning is written as one matrix product: a
vertex moves by the weighted sum of its joints' 3 x 4 transforms, so `weights [V, J] @ transforms [J, 12]`.
"""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING

import numpy as np

from .params import (
    BODY_CONT,
    BODY_HAND,
    FACE,
    HAND_CONT,
    HAND_ONE,
    HAND_PAIRS,
    HAND_SIX,
    HAND_THREE,
    JAW,
    JOINT_PARAMS,
    KEYPOINTS,
    RIGHT_HAND,
    ROOT_JOINTS,
    SCALE,
    SHAPE,
    SINGLES,
    SINGULAR,
    TRANSLATIONS,
    TRIPLES,
    WRIST_LIMITS,
    levels,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

_LN2 = math.log(2.0)
_NORM = np.float32(1e-12)  # fixed: torch `normalize`'s floor


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), _NORM)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return np.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), -1)


def matrix_from_6d(x: np.ndarray) -> np.ndarray:
    """`body.matrix_from_6d`."""
    a, b = x[..., :3], x[..., 3:]
    first = _normalize(a)
    second = _normalize(b - (first * b).sum(-1, keepdims=True) * first)
    return np.stack((first, second, _cross(first, second)), -1)


def angles_zyx(m: np.ndarray) -> np.ndarray:
    """`body.angles_zyx`."""
    c = np.hypot(m[..., 0, 0], m[..., 1, 0])
    return np.stack(
        (
            np.arctan2(m[..., 1, 0], m[..., 0, 0]),
            np.arctan2(-m[..., 2, 0], c),
            np.arctan2(m[..., 2, 1], m[..., 2, 2]),
        ),
        -1,
    )


def angles_xzy(m: np.ndarray) -> np.ndarray:
    """`body.angles_xzy`."""
    c = np.hypot(m[..., 0, 0], m[..., 0, 2])
    return np.stack(
        (
            np.arctan2(m[..., 2, 1], m[..., 1, 1]),
            np.arctan2(-m[..., 0, 1], c),
            np.arctan2(m[..., 0, 2], m[..., 0, 0]),
        ),
        -1,
    )


def _axis(angle: np.ndarray, axis: int) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    out = np.zeros((*angle.shape, 3, 3), angle.dtype)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    out[..., axis, axis] = 1
    out[..., i, i] = c
    out[..., j, j] = c
    out[..., j, i] = s
    out[..., i, j] = -s
    return out


def matrix_xyz(angles: np.ndarray) -> np.ndarray:
    """`body.matrix_xyz`: `Rz Ry Rx`."""
    return _axis(angles[..., 2], 2) @ _axis(angles[..., 1], 1) @ _axis(angles[..., 0], 0)


def matrix_xzy(angles: np.ndarray) -> np.ndarray:
    """`body.matrix_xzy`: `Rx Rz Ry`."""
    return _axis(angles[..., 0], 0) @ _axis(angles[..., 1], 2) @ _axis(angles[..., 2], 1)


def angles_xyz(m: np.ndarray) -> np.ndarray:
    """`body.angles_xyz`."""
    return angles_zyx(m)[..., ::-1]


def matrix_from_quaternion(q: np.ndarray) -> np.ndarray:
    """`body.matrix_from_quaternion` (`xyzw`, not normalised)."""
    x, y, z, w = (q[..., i] for i in range(4))
    return np.stack(
        (
            x * x - y * y - z * z + w * w, 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), -x * x + y * y - z * z + w * w, 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), -x * x - y * y + z * z + w * w,
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)  # fmt: skip


def euler_from_6d(x: np.ndarray) -> np.ndarray:
    """`body.euler_from_6d`."""
    first = _normalize(x[..., :3])
    third = _normalize(_cross(first, x[..., 3:]))
    m = np.stack((first, _cross(third, first), third), -1)
    sy = np.hypot(m[..., 0, 0], m[..., 1, 0])
    singular = sy < SINGULAR
    ex = np.where(singular, np.arctan2(-m[..., 1, 2], m[..., 1, 1]), np.arctan2(m[..., 2, 1], m[..., 2, 2]))
    ez = np.where(singular, np.float32(0), np.arctan2(m[..., 1, 0], m[..., 0, 0]))
    return np.stack((ex, np.arctan2(-m[..., 2, 0], sy), ez), -1)


def body_parameters(cont: np.ndarray) -> np.ndarray:
    """`body.body_parameters`: `[B, 260]` -> `[B, 133]`."""
    b = cont.shape[0]
    split = 6 * len(TRIPLES)
    pairs = cont[:, split : split + 2 * len(SINGLES)].reshape(b, -1, 2)
    out = np.zeros((b, 133), cont.dtype)
    out[:, [i for t in TRIPLES for i in t]] = euler_from_6d(cont[:, :split].reshape(b, -1, 6)).reshape(b, -1)
    out[:, list(SINGLES)] = np.arctan2(pairs[..., 0], pairs[..., 1])
    out[:, list(TRANSLATIONS)] = cont[:, split + 2 * len(SINGLES) :]
    return out


def hand_parameters(cont: np.ndarray) -> np.ndarray:
    """`body.hand_parameters`: `[B, 54]` -> `[B, 27]`."""
    b = cont.shape[0]
    pairs = cont[:, HAND_PAIRS].reshape(b, -1, 2)
    out = np.zeros((b, 27), cont.dtype)
    out[:, HAND_THREE] = euler_from_6d(cont[:, HAND_SIX].reshape(b, -1, 6)).reshape(b, -1)
    out[:, HAND_ONE] = np.arctan2(pairs[..., 0], pairs[..., 1])
    return out


def fix_wrist(angles: np.ndarray) -> np.ndarray:
    """`body.fix_wrist`."""
    x, z, y = angles[..., 0], angles[..., 1], angles[..., 2]
    pi = np.float32(math.pi)

    def wrap(a: np.ndarray) -> np.ndarray:
        return np.arctan2(np.sin(a), np.cos(a))

    other = np.stack((wrap(x + pi), wrap(-(z + pi)), wrap(y + pi)), -1)
    low, high = np.array(WRIST_LIMITS, angles.dtype).T

    def violation(a: np.ndarray) -> np.ndarray:
        return (np.maximum(low - a, 0) ** 2 + np.maximum(a - high, 0) ** 2).sum(-1, keepdims=True)

    return np.where(violation(other) < violation(angles), other, angles)


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`body.angle_between`."""
    trace = (a * b).sum((-2, -1))
    return np.arccos(np.clip((trace - 1) / 2, -1, 1))


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = (a[..., i] for i in range(4))
    x2, y2, z2, w2 = (b[..., i] for i in range(4))
    return np.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        -1,
    )


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    av = _cross(q[..., :3], v)
    aav = _cross(q[..., :3], av)
    return v + 2 * (av * q[..., 3:] + aav)


def _compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    qa = _normalize(a[..., 3:7])
    qb = _normalize(b[..., 3:7])
    t = a[..., :3] + a[..., 7:] * _rotate(qa, b[..., :3])
    return np.concatenate((t, _quat_mul(qa, qb), a[..., 7:] * b[..., 7:]), -1)


def _euler_quat(angles: np.ndarray) -> np.ndarray:
    half = angles * 0.5
    c, s = np.cos(half), np.sin(half)
    cr, cp, cy = c[..., 0], c[..., 1], c[..., 2]
    sr, sp, sy = s[..., 0], s[..., 1], s[..., 2]
    return np.stack(
        (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ),
        -1,
    )


_BLOCK = 24  # `mhr._BLOCK`
POSE_DIRS = "pose_dirs_blocks."  # `_BlockLayer.tables()` in a `MHR` state


class _DenseLayer:
    """`mhr._DenseLayer` in NumPy: `hidden [B, H] @ weight.T` -> `[B, 3 V]`."""

    def __init__(self, weight: np.ndarray) -> None:
        self.weight = weight

    def __call__(self, hidden: np.ndarray) -> np.ndarray:
        return hidden @ self.weight.T

    def subset(self, keep: np.ndarray) -> _DenseLayer:
        return _DenseLayer(self.weight.reshape(-1, 3, self.weight.shape[1])[keep].reshape(3 * keep.size, -1))


class _BlockLayer:
    """`mhr._BlockLayer` in NumPy: one GEMM per hidden block over the vertices that read it, then each vertex's sum.

    The full mesh: 17 MiB instead of 633 MiB, about 10x faster on the CPU.
    """

    def __init__(self, weight: np.ndarray) -> None:
        groups = weight.shape[1] // _BLOCK
        cube = weight.reshape(-1, 3, groups, _BLOCK)
        used = (cube != 0).any((1, 3))  # [V, G]
        group, vertex = np.nonzero(used.T)  # sorted by group
        blocks = cube[vertex, :, group]  # [P, 3, _BLOCK]
        self._set(
            groups,
            used.shape[0],
            group,
            vertex,
            [b.reshape(-1, _BLOCK).T for b in np.split(blocks, np.cumsum(used.sum(0))[:-1])],
        )

    def _set(
        self, groups: int, vertices: int, group: np.ndarray, vertex: np.ndarray, weights: list[np.ndarray]
    ) -> None:
        self.groups, self.group, self.vertex = groups, group, vertex
        self.weights = [w.copy() for w in weights]
        self.order = np.argsort(self.vertex, kind="stable")  # the blocks in vertex order
        lengths = np.bincount(vertex, minlength=vertices)
        self.starts = np.minimum(np.cumsum(lengths) - lengths, len(self.vertex) - 1)
        self.empty = lengths == 0

    def tables(self) -> dict[str, np.ndarray]:
        """The layer as arrays, for the conversion cache (`from_tables`): the 660 MB weight is not needed again."""
        return {
            "shape": np.array((self.groups, self.empty.size), np.int64),
            "group": self.group.astype(np.int64),
            "vertex": self.vertex.astype(np.int64),
            "weights": np.concatenate(self.weights, 1),
        }

    @classmethod
    def from_tables(cls, tables: Mapping[str, np.ndarray]) -> _BlockLayer:
        """The layer `tables` of `tables()` describe, without the dense weight."""
        groups, vertices = (int(v) for v in tables["shape"])
        group, vertex = tables["group"], tables["vertex"]
        cuts = np.cumsum(3 * np.bincount(group, minlength=groups))[:-1]
        out = cls.__new__(cls)
        out._set(groups, vertices, group, vertex, np.split(tables["weights"], cuts, 1))  # noqa: SLF001
        return out

    def __call__(self, hidden: np.ndarray) -> np.ndarray:
        b = hidden.shape[0]
        x = hidden.reshape(b, self.groups, _BLOCK)
        y = np.concatenate([x[:, g] @ w for g, w in enumerate(self.weights)], 1).reshape(b, -1, 3)[:, self.order]
        out = np.add.reduceat(y, self.starts, axis=1)
        out[:, self.empty] = 0
        return out.reshape(b, -1)

    def subset(self, keep: np.ndarray) -> _DenseLayer:
        """The dense layer of the vertices `keep` alone."""
        index = np.full(self.empty.size, -1)
        index[keep] = np.arange(keep.size)
        blocks = np.concatenate([w.T.reshape(-1, 3, _BLOCK) for w in self.weights])
        sel = index[self.vertex] >= 0
        out = np.zeros((keep.size, 3, self.groups, _BLOCK), blocks.dtype)
        out[index[self.vertex[sel]], :, self.group[sel]] = blocks[sel]
        return _DenseLayer(out.reshape(3 * keep.size, -1))


class MHR:
    """`mhr.MHR` on NumPy arrays (the archive's tensors, by their names)."""

    def __init__(self, sd: Mapping[str, np.ndarray]) -> None:
        """Build the tables; blend shapes are stored flat (`[n, 3 V]`), the correctives' output layer as blocks."""
        skel = "character_torch.skeleton."
        skin = "character_torch.linear_blend_skinning."
        self.parameter_transform = sd["character_torch.parameter_transform.parameter_transform"]
        self.offsets = sd[skel + "joint_translation_offsets"].astype(np.float64)
        self.prerotations = sd[skel + "joint_prerotations"].astype(np.float64)
        parents = sd[skel + "joint_parents"].tolist()
        joints = len(parents)
        self.levels = [(np.array(j), np.array(p)) for j, p in levels(parents)]
        self.base_shape = sd["character_torch.blend_shape.base_shape"]
        vertices = self.base_shape.shape[0]
        self.identity = sd["character_torch.blend_shape.shape_vectors"].reshape(-1, 3 * vertices)
        self.expression = sd["face_expressions_model.shape_vectors"].reshape(-1, 3 * vertices)
        self.faces = sd["character_torch.mesh.faces"].astype(np.int64)
        layers = "pose_correctives_model.pose_dirs_predictor."
        rows, cols = sd[layers + "0.sparse_indices"]
        tables = (
            {k: sd[POSE_DIRS + k] for k in ("shape", "group", "vertex", "weights")}
            if POSE_DIRS + "shape" in sd
            else None
        )
        if tables is None:
            dense = sd[layers + "2.weight"]
            self.pose_dirs: _DenseLayer | _BlockLayer = _BlockLayer(dense)
            hidden = dense.shape[1]
        else:  # the conversion cache stores the blocks, not the dense weight
            self.pose_dirs = _BlockLayer.from_tables(tables)
            hidden = self.pose_dirs.groups * _BLOCK
        sparse = np.zeros((hidden, (joints - ROOT_JOINTS) * 6), np.float32)
        sparse[rows, cols] = sd[layers + "0.sparse_weight"]
        self.sparse = sparse
        self.inverse_bind = sd[skin + "inverse_bind_pose"]
        weights = np.zeros((vertices, joints), np.float32)
        np.add.at(
            weights,
            (sd[skin + "vert_indices_flattened"], sd[skin + "skin_indices_flattened"]),
            sd[skin + "skin_weights_flattened"],
        )
        self.weights = weights

    def subset(self, keep: np.ndarray) -> MHR:
        """The model of the vertices `keep` alone: the same skeleton, a mesh of only those, without faces."""
        out = copy.copy(self)
        n = keep.size
        out.base_shape = self.base_shape[keep]
        out.identity = self.identity.reshape(self.identity.shape[0], -1, 3)[:, keep].reshape(-1, 3 * n)
        out.expression = self.expression.reshape(self.expression.shape[0], -1, 3)[:, keep].reshape(-1, 3 * n)
        out.pose_dirs = self.pose_dirs.subset(keep)
        out.weights = self.weights[keep]
        out.faces = self.faces[:0]
        return out

    def skeleton(self, joints: np.ndarray) -> np.ndarray:
        """Global skeleton states `[B, J, 8]` of joint parameters `[B, J, 7]`."""
        p = joints.astype(np.float64)
        t = p[..., :3] + self.offsets
        q = _quat_mul(
            np.broadcast_to(self.prerotations, (p.shape[0], *self.prerotations.shape)), _euler_quat(p[..., 3:6])
        )
        state = np.concatenate((t, q, np.exp(p[..., 6:7] * _LN2)), -1)
        for joint, parent in self.levels:
            state[:, joint] = _compose(state[:, parent], state[:, joint])
        return state.astype(np.float32)

    def correctives(self, joints: np.ndarray) -> np.ndarray:
        """Pose corrective offsets `[B, 3 V]` of joint parameters `[B, J, 7]`."""
        angles = joints[:, ROOT_JOINTS:, 3:6]
        c, s = np.cos(angles), np.sin(angles)
        cx, cy, cz = c[..., 0], c[..., 1], c[..., 2]
        sx, sy, sz = s[..., 0], s[..., 1], s[..., 2]
        six = np.stack(
            (cy * cz - 1, cy * sz, -sy, -cx * sz + sx * sy * cz, cx * cz + sx * sy * sz - 1, sx * cy),
            -1,
        )
        hidden = np.maximum(six.reshape(joints.shape[0], -1) @ self.sparse.T, 0)
        return self.pose_dirs(hidden)

    def skin(self, state: np.ndarray, vertices: np.ndarray) -> np.ndarray:
        """Linear blend skinning of unposed `vertices` `[B, V, 3]` with global states `[B, J, 8]`."""
        joint = _compose(state, np.broadcast_to(self.inverse_bind, state.shape))
        q = _normalize(joint[..., 3:7])[..., None, :]  # [B, J, 1, 4]
        columns = _rotate(q, np.eye(3, dtype=np.float32)) * joint[..., 7:, None]  # [B, J, column, xyz]
        transform = np.concatenate((columns, joint[..., None, :3]), -2)  # [B, J, 4, 3]
        b, j = state.shape[:2]
        blended = (self.weights @ transform.reshape(b, j, 12)).reshape(b, -1, 4, 3)
        moved = blended[:, :, 3].copy()
        for axis in range(3):
            moved += blended[:, :, axis] * vertices[:, :, axis, None]
        return moved

    def __call__(
        self, identity: np.ndarray, model: np.ndarray, expression: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """(vertices `[B, V, 3]`, global skeleton states `[B, J, 8]`) of `[B, 45]`, `[B, 204]`, `[B, 72]`."""
        b = model.shape[0]
        pad = np.zeros((b, self.parameter_transform.shape[1] - model.shape[1]), model.dtype)
        joints = np.concatenate((model, pad), 1) @ self.parameter_transform.T
        joints = joints.reshape(b, -1, JOINT_PARAMS)
        state = self.skeleton(joints)
        offsets = identity @ self.identity + self.correctives(joints)
        if expression.any():  # the release's pipeline sets the face to zero
            offsets += expression @ self.expression
        rest = self.base_shape + offsets.reshape(b, -1, 3)
        return self.skin(state, rest), state


class Rig:
    """`body.Rig` on NumPy arrays: `head` holds one pose head's tables by name (`keypoint_mapping`: 70 rows)."""

    def __init__(self, head: Mapping[str, np.ndarray], mhr: MHR, *, hand: bool) -> None:
        """`hand`: the hand branch, which poses a right hand alone and keeps only its keypoints."""
        self.head = head
        self.hand = hand
        self.mhr = mhr
        mapping = head["keypoint_mapping"][:KEYPOINTS]
        vertices = mhr.base_shape.shape[0]
        used = np.nonzero(np.abs(mapping[:, :vertices]).sum(0))[0]
        self.sparse = mhr.subset(used)
        self.sparse_mapping = np.concatenate((mapping[:, used], mapping[:, vertices:]), 1)
        self.mapping = mapping

    def split(self, raw: np.ndarray) -> dict[str, np.ndarray]:
        """`body.Rig.split`."""
        cuts = np.cumsum((6, BODY_CONT, SHAPE, SCALE, 2 * HAND_CONT, FACE))[:-1]
        rot6d, cont, shape, scale, hands, face = np.split(raw, cuts, 1)
        body = body_parameters(cont)
        body[:, BODY_HAND] = 0
        body[:, JAW] = 0
        return {
            "pose_raw": np.concatenate((rot6d, cont), 1),
            "global_rot": angles_zyx(matrix_from_6d(rot6d)),
            "body_pose": body,
            "shape": shape,
            "scale": scale,
            "hand": hands,
            "face": face * 0,
        }

    def pose(self, p: Mapping[str, np.ndarray], *, mesh: bool = False) -> dict[str, np.ndarray]:
        """`body.Rig.pose`."""
        head = self.head
        rotation = p["global_rot"]
        translation = np.zeros_like(rotation)
        if self.hand:
            rotation = angles_xyz(matrix_xyz(rotation) @ head["local_to_world_wrist"])
            offset = head["right_wrist_coords"] - head["root_coords"]
            translation = -(matrix_xyz(rotation) @ offset + head["root_coords"])
        full = np.concatenate((translation * 10, rotation, p["body_pose"][:, :130]), 1)
        left, right = p["hand"][:, :HAND_CONT], p["hand"][:, HAND_CONT:]
        for values, joints in ((left, "hand_joint_idxs_left"), (right, "hand_joint_idxs_right")):
            full[:, head[joints]] = hand_parameters(head["hand_pose_mean"] + values @ head["hand_pose_comps"])
        model = np.concatenate((full, head["scale_mean"] + p["scale"] @ head["scale_comps"]), 1)
        if self.hand:
            model[:, head["nonhand_param_idxs"]] = 0
        mhr, mapping = (self.mhr, self.mapping) if mesh else (self.sparse, self.sparse_mapping)
        vertices, state = mhr(p["shape"], model, p["face"])
        vertices, joints = vertices / 100, state[..., :3] / 100
        keypoints = mapping @ np.concatenate((vertices, joints), 1)
        if self.hand:
            keypoints[:, : RIGHT_HAND.start] = 0
            keypoints[:, RIGHT_HAND.stop :] = 0
        flip = np.array((1.0, -1.0, -1.0), np.float32)  # MHR is y up, z towards the viewer
        out = {
            "keypoints_3d": keypoints * flip,
            "joint_rotations": matrix_from_quaternion(state[..., 3:7]),
            "model_params": model,
        }
        if mesh:
            out["vertices"] = vertices * flip
            out["joint_coords"] = joints * flip
        return out


def mirrored_camera(intrinsics: np.ndarray, width: int) -> np.ndarray:
    """`pipeline.mirrored_camera`."""
    flipped = intrinsics.copy()
    flipped[0, 1] = -intrinsics[0, 1]
    flipped[0, 2] = np.float32(width) - intrinsics[0, 2]
    return flipped


def pixels(points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """`pipeline.pixels`."""
    xy = points[..., :2] * intrinsics.diagonal()[:2] + points[..., 2:] * intrinsics[:2, 2]
    xy[..., 0] += points[..., 1] * intrinsics[0, 1]  # skew
    return xy / points[..., 2:]


def project(  # noqa: PLR0913, PLR0917 - the camera's inputs
    keypoints: np.ndarray,
    camera: np.ndarray,
    intrinsics: np.ndarray,
    centre: np.ndarray,
    size: np.ndarray,
    affine: np.ndarray,
    *,
    factor: float,
    crop: int,
) -> dict[str, np.ndarray]:
    """`body.project`."""
    flipped = camera * np.array((-1.0, 1.0, -1.0), np.float32)
    s, tx, ty = flipped[..., 0], flipped[..., 1], flipped[..., 2]
    scaled = size * s * np.float32(factor) + np.float32(1e-8)
    focal = intrinsics[:, 0, 0]
    principal = intrinsics[:, :2, 2]
    shift = 2 * (centre - principal) / scaled[:, None]
    translation = np.stack((tx + shift[:, 0], ty + shift[:, 1], 2 * focal / scaled), -1)
    points = keypoints + translation[:, None]
    homogeneous = (points / points[..., 2:]) @ intrinsics.transpose(0, 2, 1)
    pixels = homogeneous[..., :2]
    in_crop = np.concatenate((pixels, np.ones_like(pixels[..., :1])), -1) @ affine.transpose(0, 2, 1)
    return {
        "translation": translation,
        "focal": focal,
        "keypoints_2d": pixels,
        "keypoints_crop": in_crop / np.float32(crop) - np.float32(0.5),
        "depth": points[..., 2],
    }
