"""The MHR body model SAM 3D Body poses: shape, pose and expression parameters -> a skinned mesh and its skeleton.

The release ships it as a TorchScript archive (`assets/mhr_model.pt`); only its tensors are read, none of its code
runs. This is the same computation:

- joint parameters = `parameter_transform @ [model parameters, 0]`, 7 per joint: translation, xyz euler angles, log2
  scale
- skeleton: local state `(offset + translation, prerotation * euler, 2 ** scale)` per joint, composed down the tree in
  float64 on the CPU (a skeleton state is `(translation, xyzw quaternion, scale)`)
- unposed vertices = mean shape + identity blend shapes + expression blend shapes + pose correctives (an MLP on the
  6D joint rotations)
- linear blend skinning with `global state * inverse bind pose`

Units are centimetres.
"""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Mapping

JOINT_PARAMS = 7  # fixed: MHR (translation 3, rotation 3, log2 scale 1)
ROOT_JOINTS = 2  # fixed: MHR (the first two joints drive no pose correctives)
_LN2 = math.log(2.0)


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of `xyzw` quaternions."""
    x1, y1, z1, w1 = a.unbind(-1)
    x2, y2, z2, w2 = b.unbind(-1)
    return torch.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        -1,
    )


def _rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """`v` rotated by unit quaternions `q`."""
    av = torch.linalg.cross(q[..., :3], v)
    aav = torch.linalg.cross(q[..., :3], av)
    return v + 2 * (av * q[..., 3:] + aav)


def _compose(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Skeleton states `[..., 8]` composed: `b` in the frame of `a`."""
    qa = F.normalize(a[..., 3:7], dim=-1)
    qb = F.normalize(b[..., 3:7], dim=-1)
    t = a[..., :3] + a[..., 7:] * _rotate(qa, b[..., :3])
    return torch.cat((t, _quat_mul(qa, qb), a[..., 7:] * b[..., 7:]), -1)


def _euler_quat(angles: torch.Tensor) -> torch.Tensor:
    """`xyzw` quaternions of xyz euler angles (roll, pitch, yaw)."""
    half = angles * 0.5
    cr, cp, cy = half.cos().unbind(-1)
    sr, sp, sy = half.sin().unbind(-1)
    return torch.stack(
        (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ),
        -1,
    )


def _levels(parents: list[int]) -> list[tuple[list[int], list[int]]]:
    """(joints, their parents) per tree depth below the roots, shallowest first."""
    depth = [0] * len(parents)
    for j in range(len(parents)):
        p = parents[j]
        while p >= 0:
            depth[j] += 1
            p = parents[p]
    return [
        ([j for j in range(len(parents)) if depth[j] == d], [parents[j] for j in range(len(parents)) if depth[j] == d])
        for d in range(1, max(depth) + 1)
    ]


class MHR:
    """The body model on one device, from the archive's tensors (`torchscript_state_dict`)."""

    def __init__(
        self, sd: Mapping[str, torch.Tensor], device: torch.device, dtype: torch.dtype = torch.float32
    ) -> None:
        """Move the tensors the computation reads to `device`; the float64 skeleton tables stay on the CPU."""

        def get(name: str) -> torch.Tensor:
            return sd[name].to(device, dtype)

        skel = "character_torch.skeleton."
        skin = "character_torch.linear_blend_skinning."
        self.parameter_transform = get("character_torch.parameter_transform.parameter_transform")
        self.offsets = sd[skel + "joint_translation_offsets"].to("cpu", torch.float64)
        self.prerotations = sd[skel + "joint_prerotations"].to("cpu", torch.float64)
        parents = sd[skel + "joint_parents"].tolist()
        self.levels = [(torch.tensor(j), torch.tensor(p)) for j, p in _levels(parents)]
        self.base_shape = get("character_torch.blend_shape.base_shape")
        self.identity = get("character_torch.blend_shape.shape_vectors")
        self.expression = get("face_expressions_model.shape_vectors")
        self.faces = sd["character_torch.mesh.faces"].to(device, torch.long)
        # pose correctives: a sparse layer without bias (dense here: 3000 x 750), ReLU, a dense layer without bias
        layers = "pose_correctives_model.pose_dirs_predictor."
        rows, cols = sd[layers + "0.sparse_indices"].long()
        self.dense = get(layers + "2.weight")
        hidden, inputs = self.dense.shape[1], (len(parents) - ROOT_JOINTS) * 6
        sparse = torch.zeros(hidden, inputs, dtype=torch.float32)
        sparse[rows, cols] = sd[layers + "0.sparse_weight"].float()
        self.sparse = sparse.to(device, dtype)
        self.inverse_bind = get(skin + "inverse_bind_pose")
        self.skin_joint = sd[skin + "skin_indices_flattened"].to(device, torch.long)
        self.skin_vertex = sd[skin + "vert_indices_flattened"].to(device, torch.long)
        self.skin_weight = get(skin + "skin_weights_flattened")

    def subset(self, vertices: torch.Tensor) -> MHR:
        """The model of `vertices` (indices) alone: the same skeleton, a mesh of only those, without faces."""
        out = copy.copy(self)
        keep = vertices.to(self.base_shape.device)
        out.base_shape = self.base_shape[keep]
        out.identity = self.identity[:, keep]
        out.expression = self.expression[:, keep]
        hidden = self.dense.shape[1]
        out.dense = self.dense.reshape(-1, 3, hidden)[keep].reshape(-1, hidden)
        index = torch.full((self.base_shape.shape[0],), -1, dtype=torch.long, device=keep.device)
        index[keep] = torch.arange(keep.numel(), device=keep.device)
        entries = (index[self.skin_vertex] >= 0).nonzero()[:, 0]
        out.skin_joint = self.skin_joint[entries]
        out.skin_vertex = index[self.skin_vertex[entries]]
        out.skin_weight = self.skin_weight[entries]
        out.faces = self.faces[:0]
        return out

    def skeleton(self, joints: torch.Tensor) -> torch.Tensor:
        """Global skeleton states `[B, J, 8]` of joint parameters `[B, J, 7]` (float64 on the CPU)."""
        p = joints.to("cpu").double()
        t = p[..., :3] + self.offsets
        q = _quat_mul(self.prerotations.expand(p.shape[0], -1, -1), _euler_quat(p[..., 3:6]))
        state = torch.cat((t, q, (p[..., 6:7] * _LN2).exp()), -1)
        for joint, parent in self.levels:
            state[:, joint] = _compose(state[:, parent], state[:, joint])
        return state.to(joints.device, joints.dtype)

    def correctives(self, joints: torch.Tensor) -> torch.Tensor:
        """Pose corrective offsets `[B, V, 3]` of joint parameters `[B, J, 7]`."""
        angles = joints[:, ROOT_JOINTS:, 3:6]
        cx, cy, cz = angles.cos().unbind(-1)
        sx, sy, sz = angles.sin().unbind(-1)
        # the first two columns of Rz @ Ry @ Rx, minus the identity's
        six = torch.stack(
            (
                cy * cz - 1,
                cy * sz,
                -sy,
                -cx * sz + sx * sy * cz,
                cx * cz + sx * sy * sz - 1,
                sx * cy,
            ),
            -1,
        )
        hidden = F.relu(six.flatten(1) @ self.sparse.T)
        return (hidden @ self.dense.T).reshape(joints.shape[0], -1, 3)

    def skin(self, state: torch.Tensor, vertices: torch.Tensor) -> torch.Tensor:
        """Linear blend skinning of unposed `vertices` `[B, V, 3]` with global states `[B, J, 8]`."""
        joint = _compose(state, self.inverse_bind.expand_as(state)).index_select(1, self.skin_joint)
        points = vertices.index_select(1, self.skin_vertex)
        moved = joint[..., :3] + _rotate(F.normalize(joint[..., 3:7], dim=-1), joint[..., 7:] * points)
        return torch.zeros_like(vertices).index_add_(1, self.skin_vertex, moved * self.skin_weight[None, :, None])

    def __call__(
        self, identity: torch.Tensor, model: torch.Tensor, expression: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(vertices `[B, V, 3]`, global skeleton states `[B, J, 8]`) of `[B, 45]`, `[B, 204]`, `[B, 72]`."""
        pad = model.new_zeros(model.shape[0], self.parameter_transform.shape[1] - model.shape[1])
        joints = torch.cat((model, pad), 1) @ self.parameter_transform.T
        joints = joints.reshape(model.shape[0], -1, JOINT_PARAMS)
        state = self.skeleton(joints)
        rest = self.base_shape + torch.einsum("nvd,bn->bvd", self.identity, identity)
        rest = rest + torch.einsum("nvd,bn->bvd", self.expression, expression) + self.correctives(joints)
        return self.skin(state, rest), state
