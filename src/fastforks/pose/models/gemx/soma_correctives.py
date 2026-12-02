"""SOMA's pose correctives as arrays, for the PyTorch and MLX bodies.

Adapted from `py-soma-x` 0.3.3 (`NVlabs/SOMA-X`, Apache-2.0, NVIDIA CORPORATION & AFFILIATES): `correctives_model.py`.
Changed: the second layer is stored as its non-zero (joint, vertex) blocks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .soma_rig import CM

if TYPE_CHECKING:
    from collections.abc import Mapping

IN = 6  # fixed: inputs per joint (two columns of its rotation)


def arrays(checkpoint: Mapping) -> dict[str, np.ndarray]:
    """The loaded `correctives_model.pt` (torch tensors, so this needs torch) -> the arrays of a body's correctives.

    `bindpose` `[78, 3, 3]`, the first layer `w1` `[6 J, J H]`, and the second layer's non-zero `blocks` `[N, H, 3]`
    (metres) with their `pair_joint` and `pair_vertex` `[N]`.
    """

    def dense(name: str) -> np.ndarray:
        value = checkpoint[name]
        return (value.to_dense() if value.is_sparse else value).float().numpy()

    if checkpoint["use_tanh"]:
        msg = "the SOMA correctives with tanh are not implemented"
        raise ValueError(msg)
    hidden = int(checkpoint["C_max"])
    first = np.repeat(np.repeat(dense("M1_mask"), IN, 0), hidden, 1)
    mask = dense("M2_mask")  # [joints, vertices]
    joints, vertices = mask.shape
    second = dense("W2").reshape(joints, hidden, vertices, 3).transpose(0, 2, 1, 3) * (mask * CM)[:, :, None, None]
    joint, vertex = np.nonzero(np.abs(second).max((2, 3)))
    return {
        "bindpose": np.ascontiguousarray(dense("bindpose"), np.float32),
        "w1": np.ascontiguousarray(dense("W1") * first, np.float32),
        "blocks": np.ascontiguousarray(second[joint, vertex], np.float32),
        "pair_joint": joint.astype(np.int64),
        "pair_vertex": vertex.astype(np.int64),
    }
