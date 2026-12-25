"""MediaPipe's two-stage landmarker pipeline (BlazeFace / palm detector -> rotated crop -> landmark network) in torch.

The networks and the image sampling run on the device, the arithmetic on their few KB of output in NumPy (`host.py`).

Follows the MediaPipe Tasks graphs (`face_detector_graph`, `hand_detector_graph`, `*_landmarks_detector_graph`):

- detector input: the image letterboxed into a square (zero padding, the aspect kept) and resized to `size` by a
  bilinear affine warp (corner convention: output pixel `i` samples the source at `i / size` of the square), scaled to
  the network's value range
- SSD decoding: fixed anchors (`w = h = 1`) at the cell centres of the stride 8 / 16 / 16 / 16 maps (2 anchors on the
  first, 6 on the second; they coincide, so one box per anchor slot), box `centre = raw / size + anchor`, sigmoid score
- weighted NMS (`min_suppression_threshold`): the boxes and keypoints of every group that overlaps the best remaining
  detection above the threshold are averaged with their scores as weights
- the crop: a square `side` around a centre at a rotation from two detector keypoints (`target_angle - atan2(-(y1 - y0),
  x1 - x0)` in pixels), shifted and scaled by the graph's `RectTransformation`, warped to the landmark network's input
  (outside the image the nearest edge pixel); the network's landmarks (crop pixels) are rotated and scaled back into
  the image
"""

from __future__ import annotations

import functools
import zipfile
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

from fastforks._core.sampling import grid_sample
from fastforks._core.upload import to_device, to_host
from fastforks.pose._runner import Forward, Runner
from fastforks.shared.tflite import TfliteNet, parse

from . import host
from .params import Params

if TYPE_CHECKING:
    from pathlib import Path

    from fastforks.pose._runner import Context

CROPS = 8  # fixed: graph cache policy (most crops per landmark network call), not architecture


def task_files(path: Path) -> dict[str, bytes]:
    """The members of a MediaPipe `.task` bundle (a zip of `.tflite` files and metadata)."""
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist()}


@functools.lru_cache(maxsize=8)
def _unit_grid(out: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The output pixels' (dx, dy) offsets `[out, out]` in units of the crop side (cached: constant per size)."""
    t = (torch.arange(out, device=device, dtype=torch.float32)) / out - 0.5
    dy, dx = torch.meshgrid(t, t, indexing="ij")
    return dx, dy


def warp(  # noqa: PLR0913, PLR0917
    image: torch.Tensor, centre: torch.Tensor, side: torch.Tensor, rot: torch.Tensor, out: int, padding: str = "border"
) -> torch.Tensor:
    """Crops `[N, 3, out, out]` of `image` `[1, 3, H, W]`: squares of `side` px at `centre`, rotated by `rot`.

    Bilinear, outside the image the nearest edge pixel (`padding="border"`, the landmark graphs' `BORDER_REPLICATE`)
    or zero (`"zeros"`, the detectors' letterbox); output pixel `i` is at `i / out` of the square (OpenCV's
    `getPerspectiveTransform` from the output corners), the source's pixel centres at integer coordinates.
    """
    grid = _grid(image.shape[-2], image.shape[-1], centre, side, rot, out)
    return grid_sample(
        image.expand(len(side), -1, -1, -1),
        grid.to(image.dtype),
        mode="bilinear",
        padding_mode=padding,
        align_corners=True,
    )


def _grid(  # noqa: PLR0913, PLR0917
    h: int, w: int, centre: torch.Tensor, side: torch.Tensor, rot: torch.Tensor, out: int
) -> torch.Tensor:
    """The `grid_sample` grid `[N, out, out, 2]` (float32, `align_corners=True`) of `warp`'s crops."""
    dx, dy = _unit_grid(out, centre.device)
    dx, dy = dx[None] * side[:, None, None], dy[None] * side[:, None, None]
    c, s = rot.cos()[:, None, None], rot.sin()[:, None, None]
    x = centre[:, 0, None, None] + c * dx - s * dy
    y = centre[:, 1, None, None] + s * dx + c * dy
    return torch.stack([x * (2 / (w - 1)) - 1, y * (2 / (h - 1)) - 1], -1)


def letterbox(image: torch.Tensor, size: int) -> torch.Tensor:
    """The detector input `[1, 3, size, size]` of `image` `[1, 3, H, W]`: the centred square, zero padded."""
    grid = _letterbox_grid(image.shape[-2], image.shape[-1], size, image.device, image.dtype)
    return grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


@functools.lru_cache(maxsize=8)
def _letterbox_grid(h: int, w: int, size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """`warp`'s grid of the centred square of an `h x w` image (cached: constant per shape, a dozen launches)."""
    centre = torch.tensor([[w / 2, h / 2]], device=device)
    return _grid(h, w, centre, centre.new_tensor([float(max(h, w))]), centre.new_zeros(1), size).to(dtype)


def _arrays(*tensors: torch.Tensor) -> tuple[np.ndarray, ...]:
    """Float32 host copies, one wait for all (widened by PyTorch: NumPy's float16 conversion is slow)."""
    return tuple(t.float().numpy() for t in to_host(*tensors))


class Landmarker(Runner):
    """Detector -> crops -> landmark network, one image per call; subclasses give the graph's constants."""

    dtypes = ("float32", "float16")
    Params = Params
    needs_boxes: ClassVar[bool] = False
    batch = 1
    detector: ClassVar[str]  # member of the `.task` bundle
    landmarker: ClassVar[str]
    detector_size: ClassVar[int]
    detector_range: ClassVar[tuple[float, float]]  # network input value range for 0..1
    keypoints: ClassVar[int]  # detector keypoints per detection
    landmark_size: ClassVar[int]
    nms_iou: ClassVar[float] = 0.3
    roi: ClassVar[dict[str, float]]  # `rois` arguments

    def __init__(self, ctx: Context) -> None:
        """Parse the bundle's two graphs into torch networks on the device."""
        super().__init__(ctx)
        files = task_files(ctx.weights()[0])
        dt = ctx.torch_dtype if ctx.device.type != "cpu" else torch.float32
        self.det = TfliteNet(parse(files[self.detector])).eval().to(ctx.device, dt)
        self.net = TfliteNet(parse(files[self.landmarker])).eval().to(ctx.device, dt)
        self.dtype = dt
        self.anchors = host.anchor_centres(self.detector_size)

    def release_graphs(self) -> None:
        """Free the CUDA graphs of both networks and their memory pools on the device."""
        self.det.replays.release()
        self.net.replays.release()

    def detect(self, image: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Detections of `image` `[1, 3, H, W]` in 0..1: scores `[N]`, boxes `[N, 4]`, keypoints `[N, K, 2]`."""
        lo, hi = self.detector_range
        x = letterbox(image, self.detector_size) * (hi - lo) + lo
        reg, cls = _arrays(*self.det(x.to(self.dtype)))
        p: Params = self.ctx.params
        found = host.decode(reg[0], cls[0], self.anchors, self.detector_size, self.keypoints, p.score_threshold)
        return host.weighted_nms(*found, self.nms_iou)

    def landmarks(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw landmarks `[N, K, 3]` (crop pixels) and presence scores `[N]` of crops `[N, 3, S, S]` in 0..1."""
        raise NotImplementedError

    def __call__(self, image: torch.Tensor, boxes: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """The faces / hands in the image with their landmarks."""
        assert boxes is None  # noqa: S101 - the task API rejects boxes for one-stage families
        p: Params = self.ctx.params
        score, box, kp = self.detect(image)
        if not len(score):
            return self.empty(image)
        shape = (image.shape[-2], image.shape[-1])
        centre, side, rot = host.rois(box, kp, shape, **self.roi)  # ty: ignore[invalid-argument-type]
        at = to_device(torch.from_numpy(np.concatenate([centre, side[:, None], rot[:, None]], 1)), image.device)
        crops = warp(image, at[:, :2], at[:, 2], at[:, 3], self.landmark_size)
        lm, presence = _arrays(*self._batches(crops))
        keep = np.flatnonzero(presence >= p.presence_threshold)
        keep = keep[np.argsort(-score[keep], kind="stable")]
        pts = host.project(lm[keep], centre[keep], side[keep], rot[keep], self.landmark_size)
        shown = np.repeat(presence[keep, None], pts.shape[1], 1)
        outs = {
            "keypoints": pts,
            "keypoint_scores": shown,
            "scores": score[keep],
            "boxes": np.concatenate([pts.min(1), pts.max(1)], -1),
        }
        flat = to_device(torch.from_numpy(np.concatenate([v.ravel() for v in outs.values()])), image.device)
        parts = flat.split([v.size for v in outs.values()])
        return {k: t.view(v.shape) for (k, v), t in zip(outs.items(), parts, strict=True)}

    def _batches(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`landmarks` of `[N, 3, S, S]` crops, `CROPS` per call: on CUDA each number of crops has its own graph."""
        lm, presence = zip(*(self.landmarks(c) for c in crops.split(CROPS)), strict=True)
        return (lm[0], presence[0]) if len(lm) == 1 else (torch.cat(lm), torch.cat(presence))

    def empty(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """No detection."""
        z = image.new_zeros(0, dtype=torch.float32)
        k = self.landmark_points
        return {"keypoints": z.view(0, k, 2), "keypoint_scores": z.view(0, k), "scores": z, "boxes": z.view(0, 4)}

    landmark_points: ClassVar[int]

    def module(self) -> torch.nn.Module:
        """The landmark network: crops `[B, 3, S, S]` RGB in [0, 1] -> raw landmarks (crop pixels) and presence."""

        def fn(_net: Any, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN401 - the network
            lm, presence = self.landmarks(x)
            return lm, presence

        return Forward(self.net, fn, output_names=("landmarks", "presence"))
