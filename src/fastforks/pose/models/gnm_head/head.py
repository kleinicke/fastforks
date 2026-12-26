"""GNM Head v4.0 (Google): identity, expression and joint rotations -> the mesh of a head.

`vertices = template + identity + expression + pose correctives`, posed by linear blend skinning over four joints
(neck, head, left eye, right eye), as upstream's `gnm/shape`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from torch import nn

from fastforks.pose._render import COLOR, MeshLook
from fastforks.pose.models.gnm_landmarks.params import EXPRESSION, IDENTITY, JOINTS, VERTICES

if TYPE_CHECKING:
    from pathlib import Path

# colour of the head's parts against the skin's: factor and offset (Google's viewer)
_PARTS = {
    "scleras": (0.6, 0.4),
    "irises": (0.6, 0.0),
    "gums": (0.7, 0.0),
    "teeth": (0.6, 0.4),
    "tongue": (0.7, 0.0),
    "mouth_sock": (0.7, 0.0),
}
_LINE = 5e-5  # metres: half the width of the lines along the edges of the skin's quads
_PARENTS = (-1, 0, 1, 1)  # fixed: architecture (neck, head, left eye, right eye)


def look(path: Path) -> MeshLook:
    """The head as Google draws it: blue with lighter eyes and teeth, the edges of its quads, no cornea."""
    with np.load(path, allow_pickle=False) as z:
        names = [str(n) for n in z["vertex_group_names"]]
        groups, quads, triangles = z["vertex_groups"] > 0, z["quads"].astype(np.int64), z["triangles"].astype(np.int64)
    colors = np.tile(np.array(COLOR, np.float32), (VERTICES, 1))
    for name, (factor, offset) in _PARTS.items():
        part = groups[names.index(name)]
        colors[part] = colors[part] * factor + offset

    def key(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.minimum(a, b) * VERTICES + np.maximum(a, b)

    drawn = triangles[~groups[names.index("eye_exteriors")][triangles].any(1)]
    skin = groups[names.index("skin_exterior")][drawn].all(1, keepdims=True)
    edges = np.isin(key(np.roll(drawn, -1, 1), np.roll(drawn, 1, 1)), key(quads, np.roll(quads, -1, 1)))
    lines = np.where(edges & skin, _LINE, 0).astype(np.float32)
    return MeshLook(torch.from_numpy(drawn), torch.from_numpy(colors), torch.from_numpy(lines))


class Posed(NamedTuple):
    """Heads in the head model's own coordinates, in metres."""

    vertices: torch.Tensor  # [P, V, 3]
    joints: torch.Tensor  # [P, 4, 3]


class Head(nn.Module):
    """The body model's tables: the offsets in `dtype`, everything else in float32."""

    offsets: torch.Tensor
    template: torch.Tensor
    joints: torch.Tensor
    joint_offsets: torch.Tensor
    skinning: torch.Tensor

    def __init__(self, path: Path, dtype: torch.dtype) -> None:
        """Read `gnm_head.npz`."""
        super().__init__()
        with np.load(path, allow_pickle=False) as z:
            offsets = torch.empty(IDENTITY + EXPRESSION + 9 * JOINTS, 3 * VERTICES, dtype=dtype)
            names = ("vertex_identity_basis", "expression_basis", "pose_correctives_regressor")
            for part, name in zip(offsets.split((IDENTITY, EXPRESSION, 9 * JOINTS)), names, strict=True):
                part.copy_(torch.from_numpy(z[name]).flatten(1))
            self.register_buffer("offsets", offsets)
            self.register_buffer("template", torch.from_numpy(z["template_vertex_positions"]).flatten())
            self.register_buffer("joints", torch.from_numpy(z["template_joint_positions"]).flatten())
            self.register_buffer("joint_offsets", torch.from_numpy(z["joint_identity_basis"]).flatten(1))
            self.register_buffer("skinning", torch.from_numpy(z["skinning_weights"]).T.contiguous())
            self.faces = torch.from_numpy(z["triangles"]).long()

    def forward(self, identity: torch.Tensor, expression: torch.Tensor, rotations: torch.Tensor) -> Posed:
        """Pose heads: `[P, 253]`, `[P, 383]`, `[P, 4, 3, 3]` rotations relative to the parent joint (float32)."""
        bend = rotations - torch.eye(3, device=rotations.device)
        weights = torch.cat((identity, expression, bend.flatten(1)), 1).to(self.offsets.dtype)
        rest = ((weights @ self.offsets).float() + self.template).unflatten(1, (-1, 3))
        joints = (identity @ self.joint_offsets + self.joints).unflatten(1, (-1, 3))
        turns, places = [rotations[:, 0]], [joints[:, 0]]
        for j, parent in enumerate(_PARENTS[1:], 1):
            turns.append(turns[parent] @ rotations[:, j])
            places.append(places[parent] + (turns[parent] @ (joints[:, j] - joints[:, parent])[..., None])[..., 0])
        turn, place = torch.stack(turns, 1), torch.stack(places, 1)
        shift = place - (turn @ joints[..., None])[..., 0]
        # skin: sum over joints of w (R x + t)
        blended = (self.skinning @ turn.flatten(2)).unflatten(-1, (3, 3))
        vertices = (blended @ rest[..., None])[..., 0] + self.skinning @ shift
        return Posed(vertices, place)
