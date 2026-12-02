"""MediaPipe Hand Landmarker on Apple MLX: NumPy in and out, no torch (see `mediapipe_face.mlx`)."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from fastforks.pose.models.mediapipe_face.mlx import MlxLandmarker
from fastforks.pose.models.mediapipe_face.params import Params

__all__ = ["RUNNERS", "MlxPortable", "Params"]


class MlxPortable(MlxLandmarker):
    """Palm detector -> hand landmark network (21 landmarks)."""

    detector = "hand_detector.tflite"
    landmarker = "hand_landmarks_detector.tflite"
    detector_size = 192
    detector_range = (0.0, 1.0)
    keypoints = 7
    landmark_size = 224
    landmark_points = 21
    # The Tasks graph sets the target angle 90 in the radians field (not `_degrees`): 90 rad = 116.62 deg wrapped.
    roi: ClassVar[dict[str, float]] = {"start": 0, "end": 2, "target": 90.0, "scale": 2.6, "shift_y": -0.5}

    def landmarks(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Landmarks `[N, 21, 3]` in crop pixels and the hand presence probability `[N]`."""
        lm, flag, _hand, _world = self.net.arrays(crops)
        return lm.reshape(len(crops), 21, 3), flag.reshape(len(crops)).astype(np.float32)


RUNNERS = {"portable_mlx": MlxPortable}
