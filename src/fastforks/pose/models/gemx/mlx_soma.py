"""The SOMA body model on Apple MLX: Body Pose's parameters -> 77 joints and the 18056-vertex mesh, in metres.

The skeleton (`soma_fit`, `soma_pose`) is NumPy on the CPU; the pose correctives and the final skinning run on MLX.

Adapted from `py-soma-x` 0.3.3 (`NVlabs/SOMA-X`, Apache-2.0, NVIDIA CORPORATION & AFFILIATES): `body/soma.py` and
`correctives_model.py`. Changed: hand-written in MLX; the second layer of the correctives is stored as its non-zero
(joint, vertex) blocks. Float32.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx

from .soma_fit import Fitter
from .soma_pose import pose
from .soma_rig import CM, inverse

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .soma_rig import Rig

_IN = 6  # fixed: inputs per joint (two columns of its rotation)
_FEET = 4  # fixed: bone scales Body Pose does not predict (they are 1)


def correctives_arrays(checkpoint: Mapping) -> dict[str, mx.array]:
    """The loaded `correctives_model.pt` (torch tensors) -> `Body`'s arrays. The only function that needs torch."""

    def dense(name: str) -> np.ndarray:
        value = checkpoint[name]
        return (value.to_dense() if value.is_sparse else value).float().numpy()

    hidden = int(checkpoint["C_max"])
    if checkpoint["use_tanh"]:
        msg = "the SOMA correctives with tanh are not implemented"
        raise ValueError(msg)
    first = np.repeat(np.repeat(dense("M1_mask"), _IN, 0), hidden, 1)
    mask = dense("M2_mask")  # [joints, vertices]
    joints, vertices = mask.shape
    second = dense("W2").reshape(joints, hidden, vertices, 3).transpose(0, 2, 1, 3) * (mask * CM)[:, :, None, None]
    joint, vertex = np.nonzero(np.abs(second).max((2, 3)))
    return {
        "bindpose": mx.array(dense("bindpose")),
        "w1": mx.array(dense("W1") * first),
        "blocks": mx.array(np.ascontiguousarray(second[joint, vertex], np.float32)),
        "pair_joint": mx.array(joint.astype(np.int32)),
        "pair_vertex": mx.array(vertex.astype(np.int32)),
    }


def correctives(p: Mapping[str, mx.array], rotations: mx.array, vertices: int) -> mx.array:
    """Rotations `[B, 78, 3, 3]` relative to the bind pose -> the vertex offsets `[B, V, 3]` in metres."""
    batch, joints = rotations.shape[:2]
    x = p["bindpose"].swapaxes(1, 2) @ rotations - mx.eye(3)
    z = mx.maximum(x[..., :2].reshape(batch, joints * _IN) @ p["w1"], 0)
    pairs = z.reshape(batch, joints, -1)[:, p["pair_joint"]]
    offsets = (pairs[:, :, None] @ p["blocks"])[:, :, 0]
    return mx.zeros((batch, vertices, 3)).at[:, p["pair_vertex"]].add(offsets)


class Body:
    """A rig and its correctives, ready to pose people."""

    def __init__(self, rig: Rig, converted: Mapping[str, mx.array]) -> None:
        """`rig`: `soma_rig.load`; `converted`: `correctives_arrays`."""
        self.rig = rig
        self.fit = Fitter(rig)
        self.weights = mx.array(self.fit.weights)
        self.correctives = dict(converted)

    def __call__(
        self, identity: np.ndarray, scales: np.ndarray, rotations: np.ndarray, translation: np.ndarray
    ) -> dict[str, mx.array]:
        """One person per row, all from Body Pose.

        `identity` `[B, 128]`, `scales` `[B, 57]` (its `scale_params`; the first, the global scale, is always 1),
        `rotations` `[B, 77, 3, 3]` (`global_orient`, then `body_pose`), `translation` `[B, 3]` (`host.translation`).
        Returns `joints` `[B, 77, 3]` and `vertices` `[B, V, 3]`.
        """
        person = self.fit(np.array(identity, np.float32))
        bones = np.ones((len(person.rest), len(self.rig.scale_joints)), np.float32)
        bones[:, :-_FEET] = np.array(scales, np.float32)[:, 1:]
        posed = pose(self.rig, person.bind, np.array(rotations), bones, np.array(translation, np.float32))
        rest = mx.array(person.rest)
        shaped = rest + correctives(self.correctives, mx.array(posed.rotations), rest.shape[1])
        transforms = mx.array(posed.world @ inverse(person.bind))
        blended = (self.weights @ transforms[:, :, :3].reshape(len(rest), -1, 12)).reshape(len(rest), -1, 3, 4)
        vertices = (blended[..., :3] @ shaped[..., None])[..., 0] + blended[..., 3]
        out = {"joints": mx.array(posed.joints), "vertices": vertices}
        mx.eval(out)
        return out
