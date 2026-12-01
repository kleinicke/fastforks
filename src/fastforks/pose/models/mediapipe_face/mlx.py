"""MediaPipe Face Landmarker on Apple MLX: NumPy in and out, no torch.

An array runner (`Runner.arrays = "numpy"`): the bundle's two graphs are parsed in NumPy (`shared.tflite_parse`) and run
by `shared.mlx_tflite`; the letterbox, crops, SSD decoding, weighted NMS and projection are `host.py`'s. `model.py`
keeps the torch runners.
"""

from __future__ import annotations

import zipfile
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.pose._runner import Runner
from fastforks.shared.tflite_parse import parse

from .host import anchor_centres, decode, letterbox, project, rois, warp, weighted_nms
from .params import Params

if TYPE_CHECKING:
    from pathlib import Path

    from fastforks.pose._runner import Context

__all__ = ["RUNNERS", "MlxLandmarker", "MlxPortable"]


def task_files(path: Path) -> dict[str, bytes]:
    """The members of a MediaPipe `.task` bundle (a zip of `.tflite` files and metadata)."""
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist()}


class MlxLandmarker(Runner):
    """Detector -> crops -> landmark network on MLX, one image per call; subclasses give the graph's constants."""

    arrays = "numpy"
    dtypes = ("float32",)  # the graphs are float32 (as the torch runner on MLX)
    Params = Params
    needs_boxes: ClassVar[bool] = False
    batch = 1
    CACHE_MB: ClassVar[int] = 256  # fixed: MLX buffer cache while this runner is the active one
    detector: ClassVar[str]  # member of the `.task` bundle
    landmarker: ClassVar[str]
    detector_size: ClassVar[int]
    detector_range: ClassVar[tuple[float, float]]  # network input value range for 0..1
    keypoints: ClassVar[int]  # detector keypoints per detection
    landmark_size: ClassVar[int]
    landmark_points: ClassVar[int]
    nms_iou: ClassVar[float] = 0.3
    roi: ClassVar[dict[str, float]]  # `rois` arguments

    def __init__(self, ctx: Context) -> None:
        """Parse the bundle's graphs into MLX networks."""
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_tflite import MlxTfliteNet  # noqa: PLC0415

        super().__init__(ctx)
        files = task_files(ctx.weights()[0])
        self.det = MlxTfliteNet(parse(files[self.detector]), ctx.dtype)
        self.net = MlxTfliteNet(parse(files[self.landmarker]), ctx.dtype)
        self.anchors = anchor_centres(self.detector_size)
        request_cache(self, self.CACHE_MB)

    def detect(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Detections of `image` `[1, 3, H, W]` in 0..1: scores `[N]`, boxes `[N, 4]`, keypoints `[N, K, 2]`."""
        lo, hi = self.detector_range
        x = letterbox(image, self.detector_size) * np.float32(hi - lo) + np.float32(lo)
        reg, cls = self.det.arrays(x)
        score, box, kp = decode(reg, cls, self.anchors, self.detector_size, self.keypoints)
        p: Params = self.ctx.params
        return weighted_nms(score[0], box[0], kp[0], p.score_threshold, self.nms_iou)

    def landmarks(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Raw landmarks `[N, K, 3]` (crop pixels) and presence scores `[N]` of crops `[N, 3, S, S]` in 0..1."""
        raise NotImplementedError

    def people(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """The faces / hands in `image` `[1, 3, H, W]` with their landmarks."""
        p: Params = self.ctx.params
        score, box, kp = self.detect(image)
        if not len(score):
            z = np.zeros(0, np.float32)
            k = self.landmark_points
            return {
                "keypoints": z.reshape(0, k, 2),
                "keypoint_scores": z.reshape(0, k),
                "scores": z,
                "boxes": z.reshape(0, 4),
            }
        centre, side, rot = rois(box, kp, (image.shape[-2], image.shape[-1]), **self.roi)  # ty: ignore[invalid-argument-type]
        lm, presence = self.landmarks(warp(image, centre, side, rot, self.landmark_size))
        keep = presence >= p.presence_threshold
        pts = project(lm, centre, side, rot, self.landmark_size)[keep]
        score, presence = score[keep], presence[keep]
        order = np.argsort(-score, kind="stable")
        pts, score, presence = pts[order], score[order], presence[order]
        return {
            "keypoints": pts,
            "keypoint_scores": np.repeat(presence[:, None], pts.shape[1], 1),
            "scores": score,
            "boxes": np.concatenate([pts.min(1), pts.max(1)], -1),
        }

    def estimate_batch(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, images: np.ndarray, boxes: list[np.ndarray]
    ) -> list[dict[str, np.ndarray]]:
        """The people of each image of `[B, 3, H, W]`."""
        assert all(b is None for b in boxes)  # noqa: S101 - one-stage: the task API passes no boxes
        return [self.people(images[i : i + 1]) for i in range(images.shape[0])]

    def __call__(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, boxes: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """The faces / hands in the image with their landmarks."""
        assert boxes is None  # noqa: S101 - the task API rejects boxes for one-stage families
        return self.people(image)


class MlxPortable(MlxLandmarker):
    """Face: BlazeFace short-range -> face mesh (478 landmarks)."""

    detector = "face_detector.tflite"
    landmarker = "face_landmarks_detector.tflite"
    detector_size = 128
    detector_range = (-1.0, 1.0)
    keypoints = 6
    landmark_size = 256
    landmark_points = 478
    roi: ClassVar[dict[str, float]] = {"start": 0, "end": 1, "target": 0.0, "scale": 1.5, "shift_y": 0.0}

    def landmarks(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Landmarks `[N, 478, 3]` in crop pixels and the presence probability `[N]`."""
        lm, flag, _ = self.net.arrays(crops)
        presence = 1 / (1 + np.exp(-flag.reshape(len(crops)).astype(np.float64)))
        return lm.reshape(len(crops), 478, 3), presence.astype(np.float32)


RUNNERS = {"portable_mlx": MlxPortable}
