"""MediaPipe Face Landmarker: the Tasks graph's constants, the landmarks' depth and the blendshapes (NumPy)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from fastforks.shared.tflite_parse import CONCATENATION, CONV_2D, DEQUANTIZE, MUL, parse

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .params import FaceParams

__all__ = ["Blendshapes", "FaceGraph"]

# fixed: the landmarks the blendshape network reads (MediaPipe `face_blendshapes_graph.cc`, `kLandmarksSubsetIdxs`)
SUBSET = (
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80,
    81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153,
    154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251,
    263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318,
    321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386,
    387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
)  # fmt: skip
SHAPES = 52
EPS = np.float32(1.0132789611816406e-06)  # fixed: the graph's LayerNorm epsilon


class Blendshapes:
    """`face_blendshapes.tflite`: an MLP-Mixer from the 2D landmarks to 52 expression scores (0.03 GFLOP: host)."""

    def __init__(self, data: bytes) -> None:
        """Read the weights in the file's operator order: embeddings, four mixer blocks, read-out."""
        g = parse(data)
        half = {op.outputs[0]: g.consts[op.inputs[0]].astype(np.float32) for op in g.ops if op.code == DEQUANTIZE}
        # 1x1 convolutions `[out, 1, 1, in]`: dense layers
        dense = [(half[o.inputs[1]], half[o.inputs[2]]) for o in g.ops if o.code == CONV_2D]
        self.dense = [(w.reshape(len(w), -1).T, b) for w, b in dense]
        self.scale, *self.gains = [half[i] for o in g.ops if o.code == MUL for i in o.inputs if i in half]
        self.token = next(half[o.inputs[0]] for o in g.ops if o.code == CONCATENATION).reshape(1, 1, -1)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Scores `[N, 52]` in 0..1 of the faces' landmarks `[N, 478, 2]` in pixels."""
        x = points[:, SUBSET].astype(np.float32)
        x -= x.mean(1, keepdims=True)
        x *= self.scale / np.sqrt((x * x).sum(-1, keepdims=True)).mean(1, keepdims=True)
        (first, second), *blocks, last = self._layers()
        x = _dense(_dense(x.swapaxes(1, 2), first).swapaxes(1, 2), second)
        x = np.concatenate([np.repeat(self.token, len(x), 0), x], 1)
        for i, (up, down) in enumerate(blocks):  # over the landmarks, then over the channels
            y = _norm(x, self.gains[i])
            y = y.swapaxes(1, 2) if i % 2 == 0 else y
            y = _dense(np.maximum(_dense(y, up), 0), down)
            x = x + (y.swapaxes(1, 2) if i % 2 == 0 else y)
        return 1 / (1 + np.exp(-_dense(x[:, 0], last)))

    def _layers(self) -> list[Any]:
        d = self.dense
        return [*((d[i], d[i + 1]) for i in range(0, len(d) - 1, 2)), d[-1]]


def _dense(x: np.ndarray, layer: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return x @ layer[0] + layer[1]


def _norm(x: np.ndarray, gain: np.ndarray) -> np.ndarray:
    x = x - x.mean(-1, keepdims=True)
    return x * (gain / np.sqrt((x * x).mean(-1, keepdims=True) + EPS))


class FaceGraph:
    """BlazeFace short-range -> face mesh (478 landmarks); mixed into the runners before their `Landmarker`."""

    detector = "face_detector.tflite"
    landmarker = "face_landmarks_detector.tflite"
    detector_size = 128
    detector_range = (-1.0, 1.0)
    keypoints = 6
    landmark_size = 256
    landmark_points = 478
    roi: ClassVar[dict[str, float]] = {"start": 0, "end": 1, "target": 0.0, "scale": 1.5, "shift_y": 0.0}
    extra_shapes: Mapping[str, tuple[int, ...]] = {"keypoint_depths": (478,)}
    blendshapes: Blendshapes | None = None
    ctx: Any

    def prepare(self, files: dict[str, bytes]) -> None:
        """The blendshape network, if asked for."""
        p: FaceParams = self.ctx.params
        if p.blendshapes:
            self.blendshapes = Blendshapes(files["face_blendshapes.tflite"])
            self.extra_shapes = {**self.extra_shapes, "blendshapes": (SHAPES,)}

    @staticmethod
    def extras(raw: tuple[np.ndarray, ...], side: np.ndarray, rot: np.ndarray) -> dict[str, np.ndarray]:  # noqa: ARG004
        """The landmarks' relative depth `[N, 478]`, scaled from crop to image pixels like x."""
        depth = raw[0][..., 2] * (side[:, None] / np.float32(FaceGraph.landmark_size))
        return {"keypoint_depths": depth.astype(np.float32)}

    def refine(self, found: dict[str, np.ndarray]) -> None:
        """The faces' expression scores from their landmarks."""
        if self.blendshapes is not None:
            found["blendshapes"] = self.blendshapes(found["keypoints"])
