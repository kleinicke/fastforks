"""MediaPipe Hand Landmarker runners: one image -> the hands in it, each with 21 landmarks.

Tasks graph `hand_landmarker`: the palm detector (192 x 192 letterboxed input in 0..1; 7 keypoints; score threshold 0.5,
weighted NMS 0.3) -> a crop 2.6x the palm's longer side, shifted by half a palm towards the fingers and rotated by the
graph's target angle minus the wrist-to-middle-finger-base direction -> the landmark network (224 x 224 input in 0..1;
21 landmarks and a hand presence probability). Landmarks are in input pixels in COCO-WholeBody hand order (wrist, then
thumb ... little finger); the network's relative depth is not returned. `keypoints_3d` are its world landmarks
(metres around the hand's centre, rotated back from the crop) and `right_hand` its handedness (`host.py`).
`keypoint_scores` repeats the presence score, `scores` is the detector's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.pose.models.mediapipe_face.blaze import Landmarker, Params
from fastforks.shared import mlx_wrap

from .host import HandGraph

if TYPE_CHECKING:
    import torch

__all__ = ["RUNNERS", "Params"]


class Portable(HandGraph, Landmarker):
    """The two graphs run as torch operators (fp16 on CUDA, decoding and projection in float32)."""

    def landmarks(self, crops: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Landmarks `[N, 21, 3]` in crop pixels, the hand presence probability `[N]` and `HandGraph.extras`' inputs."""
        lm, flag, right, world = self.net(crops.to(self.dtype))
        return lm.reshape(len(crops), 21, 3), flag.reshape(len(crops)).float(), right, world


RUNNERS = {"portable": Portable}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port of the torch net
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
