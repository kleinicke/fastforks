"""MediaPipe Face Landmarker runners: one image -> the faces in it, each with 478 landmarks.

Tasks graph `face_landmarker`: BlazeFace short-range (128 x 128 letterboxed input in -1..1; 6 keypoints; score
threshold 0.5, weighted NMS 0.3) -> a crop 1.5x the face's longer side, rotated so the line from the right to the left
eye is horizontal -> the face mesh (256 x 256 input in 0..1; 468 face + 10 iris landmarks and a presence logit).
Landmarks are in input pixels (x, y; the network's relative depth is not returned); `keypoint_scores` repeats the
presence score, `scores` is the detector's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from fastforks.shared import mlx_wrap

from .blaze import Landmarker, MlxLandmarker, Params

if TYPE_CHECKING:
    import torch

__all__ = ["RUNNERS", "Params"]


class Portable(Landmarker):
    """The two graphs run as torch operators (fp16 on CUDA, decoding and projection in float32)."""

    detector = "face_detector.tflite"
    landmarker = "face_landmarks_detector.tflite"
    detector_size = 128
    detector_range = (-1.0, 1.0)
    keypoints = 6
    landmark_size = 256
    landmark_points = 478
    roi: ClassVar[dict[str, float]] = {"start": 0, "end": 1, "target": 0.0, "scale": 1.5, "shift_y": 0.0}

    def landmarks(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Landmarks `[N, 478, 3]` in crop pixels and the presence probability `[N]`."""
        lm, flag, _ = self.net(crops.to(self.dtype))
        return lm.reshape(len(crops), 478, 3), flag.reshape(len(crops)).float().sigmoid()


class _MlxPortable(MlxLandmarker, Portable):
    """Apple MLX: both graphs run by `mlx_tflite`, in float32 (launch bound: float16 is no faster, costs pixels)."""


RUNNERS = {"portable": Portable, "portable_mlx": _MlxPortable}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port of the torch net
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
