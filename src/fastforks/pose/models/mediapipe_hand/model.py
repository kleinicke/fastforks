"""MediaPipe Hand Landmarker runners: one image -> the hands in it, each with 21 landmarks.

Tasks graph `hand_landmarker`: the palm detector (192 x 192 letterboxed input in 0..1; 7 keypoints; score threshold 0.5,
weighted NMS 0.3) -> a crop 2.6x the palm's longer side, shifted by half a palm towards the fingers and rotated by the
graph's target angle minus the wrist-to-middle-finger-base direction -> the landmark network (224 x 224 input in 0..1;
21 landmarks and a hand presence probability). Landmarks are in input pixels in COCO-WholeBody hand order (wrist, then
thumb ... little finger); the network's relative depth, world landmarks and handedness are not returned.
`keypoint_scores` repeats the presence score, `scores` is the detector's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from fastforks.pose.models.mediapipe_face.blaze import Landmarker, MlxLandmarker, Params
from fastforks.shared import mlx_wrap

if TYPE_CHECKING:
    import torch

__all__ = ["RUNNERS", "Params"]


class Portable(Landmarker):
    """The two graphs run as torch operators (fp16 on CUDA, decoding and projection in float32)."""

    detector = "hand_detector.tflite"
    landmarker = "hand_landmarks_detector.tflite"
    detector_size = 192
    detector_range = (0.0, 1.0)
    keypoints = 7
    landmark_size = 224
    landmark_points = 21
    # The Tasks graph sets the target angle 90 in the radians field (not `_degrees`): 90 rad = 116.62 deg wrapped.
    roi: ClassVar[dict[str, float]] = {"start": 0, "end": 2, "target": 90.0, "scale": 2.6, "shift_y": -0.5}

    def landmarks(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Landmarks `[N, 21, 3]` in crop pixels and the hand presence probability `[N]`."""
        lm, flag, _hand, _world = self.net(crops.to(self.dtype))
        return lm.reshape(len(crops), 21, 3), flag.reshape(len(crops)).float()


class _MlxPortable(MlxLandmarker, Portable):
    """Apple MLX: both graphs run by `mlx_tflite`, in float32 (launch bound: float16 is no faster, costs pixels)."""


RUNNERS = {"portable": Portable, "portable_mlx": _MlxPortable}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port of the torch net
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
