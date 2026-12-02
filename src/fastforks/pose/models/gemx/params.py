"""GEM-X Body Pose's sizes: no torch."""

from __future__ import annotations

JOINTS = 77  # fixed: SOMA public joints without the virtual root (the pelvis carries the translation)
IDENTITY = 128  # fixed: SOMA identity coefficients
SCALES = 57  # fixed: global scale and 56 bone scales
SIZE = 256  # fixed: the crops the network was trained on


def mesh_shapes(vertices: int) -> dict[str, tuple[int, ...]]:
    """Per-person shape of every mesh output (`MeshRunner.mesh_shapes`) of a body model with `vertices` vertices."""
    return {
        "keypoints_3d": (JOINTS, 3),
        "vertices": (vertices, 3),
        "translation": (3,),
        "focal": (),
        "shape_params": (IDENTITY,),
        "scale_params": (SCALES,),
        "joint_coords": (JOINTS, 3),
        "joint_rotations": (JOINTS, 3, 3),
    }
