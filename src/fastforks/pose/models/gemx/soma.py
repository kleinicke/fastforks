"""The SOMA body model in plain PyTorch: Body Pose's parameters -> 77 joints and the 18056-vertex mesh, in metres.

The skeleton (`soma_fit`, `soma_pose`) is NumPy on the CPU; the pose correctives and the final skinning run in
PyTorch on the model's device.

Adapted from `py-soma-x` 0.3.3 (`NVlabs/SOMA-X`, Apache-2.0, NVIDIA CORPORATION & AFFILIATES): `body/soma.py` and
`correctives_model.py`. Changed: see `soma_correctives`. Float32.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from .cuda import GpuFitter, affine, shared_matmul
from .soma_correctives import IN
from .soma_fit import Fitter
from .soma_pose import pose
from .soma_rig import inverse

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .soma_rig import Rig

_FEET = 4  # fixed: bone scales Body Pose does not predict (they are 1)


def correctives(p: Mapping[str, torch.Tensor], rotations: torch.Tensor, vertices: int) -> torch.Tensor:
    """Rotations `[B, 78, 3, 3]` relative to the bind pose -> the vertex offsets `[B, V, 3]` in metres."""
    batch, joints = rotations.shape[:2]
    x = p["bindpose"].transpose(1, 2) @ rotations - torch.eye(3, device=rotations.device)
    z = (x[..., :2].reshape(batch, joints * IN) @ p["w1"]).clamp_min(0)
    pairs = z.reshape(batch, joints, -1)[:, p["pair_joint"]]
    offsets = torch.bmm(pairs.transpose(0, 1), p["blocks"])  # [P, B, 3]: no per-person copy of the blocks
    return offsets.new_zeros(vertices, batch, 3).index_add_(0, p["pair_vertex"], offsets).transpose(0, 1)


class Body:
    """A rig and its correctives, ready to pose people."""

    def __init__(self, rig: Rig, converted: Mapping[str, np.ndarray], device: torch.device) -> None:
        """`rig`: `soma_rig.load`; `converted`: `soma_correctives.arrays`."""
        self.rig = rig
        self.fit = GpuFitter(rig, device) if device.type == "cuda" else Fitter(rig)
        self.device = device
        self.weights = torch.from_numpy(self.fit.weights).to(device)
        self.correctives = {k: torch.from_numpy(v).to(device) for k, v in converted.items()}

    def __call__(
        self, identity: np.ndarray, scales: np.ndarray, rotations: np.ndarray, translation: np.ndarray
    ) -> dict[str, torch.Tensor]:
        """One person per row, all from Body Pose.

        `identity` `[B, 128]`, `scales` `[B, 57]` (its `scale_params`; the first, the global scale, is always 1),
        `rotations` `[B, 77, 3, 3]` (`global_orient`, then `body_pose`), `translation` `[B, 3]` (`host.translation`).
        Returns `joints` `[B, 77, 3]` and `vertices` `[B, V, 3]` on the device.
        """
        person = self.fit(np.asarray(identity, np.float32))
        bones = np.ones((len(person.rest), len(self.rig.scale_joints)), np.float32)
        bones[:, :-_FEET] = np.asarray(scales, np.float32)[:, 1:]
        posed = pose(self.rig, person.bind, np.asarray(rotations), bones, np.asarray(translation, np.float32))

        def put(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(self.device)

        rest = person.rest if isinstance(person.rest, torch.Tensor) else put(person.rest)
        shaped = rest + correctives(self.correctives, put(posed.rotations), rest.shape[1])
        transforms = put(posed.world @ inverse(person.bind))
        blended = shared_matmul(self.weights, transforms[:, :, :3].reshape(len(rest), -1, 12))
        vertices = affine(blended.view(len(rest), -1, 3, 4), shaped)
        return {"joints": put(posed.joints), "vertices": vertices}
