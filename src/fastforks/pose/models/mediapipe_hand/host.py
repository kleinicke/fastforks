"""MediaPipe Hand Landmarker: the Tasks graph's constants and its hand outputs (NumPy, for both runners)."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["HandGraph"]


class HandGraph:
    """Palm detector -> hand landmark network (21 landmarks); mixed into the runners before their `Landmarker`."""

    detector = "hand_detector.tflite"
    landmarker = "hand_landmarks_detector.tflite"
    detector_size = 192
    detector_range = (0.0, 1.0)
    keypoints = 7
    landmark_size = 224
    landmark_points = 21
    # The Tasks graph sets the target angle 90 in the radians field (not `_degrees`): 90 rad = 116.62 deg wrapped.
    roi: ClassVar[dict[str, float]] = {"start": 0, "end": 2, "target": 90.0, "scale": 2.6, "shift_y": -0.5}
    extra_shapes: ClassVar[Mapping[str, tuple[int, ...]]] = {"keypoints_3d": (21, 3), "right_hand": ()}

    @staticmethod
    def extras(raw: tuple[np.ndarray, ...], side: np.ndarray, rot: np.ndarray) -> dict[str, np.ndarray]:  # noqa: ARG004
        """`extra_shapes` of the network's handedness `[N, 1]` and world landmarks `[N, 63]` (metres, crop axes)."""
        _, right, world = raw
        x, y, z = np.moveaxis(world.reshape(len(rot), 21, 3), -1, 0)
        c, s = np.cos(rot)[:, None], np.sin(rot)[:, None]
        points = np.stack([c * x - s * y, s * x + c * y, z], -1)
        return {"keypoints_3d": points.astype(np.float32), "right_hand": right.reshape(len(rot)).astype(np.float32)}
