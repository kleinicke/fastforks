"""MediaPipe Hand Landmarker on Apple MLX: NumPy in and out, no torch (see `mediapipe_face.mlx`)."""

from __future__ import annotations

import numpy as np

from fastforks.pose.models.mediapipe_face.mlx import MlxLandmarker
from fastforks.pose.models.mediapipe_face.params import Params

from .host import HandGraph

__all__ = ["RUNNERS", "MlxPortable", "Params"]


class MlxPortable(HandGraph, MlxLandmarker):
    """Palm detector -> hand landmark network (21 landmarks)."""

    def landmarks(self, crops: np.ndarray) -> tuple[np.ndarray, ...]:
        """Landmarks `[N, 21, 3]` in crop pixels, the hand presence probability `[N]` and `HandGraph.extras`' inputs."""
        lm, flag, right, world = self.net.arrays(crops)
        return lm.reshape(len(crops), 21, 3), flag.reshape(len(crops)).astype(np.float32), right, world


RUNNERS = {"portable_mlx": MlxPortable}
