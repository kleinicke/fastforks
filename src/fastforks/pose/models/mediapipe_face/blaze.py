"""MediaPipe's two-stage landmarker pipeline (BlazeFace / palm detector -> rotated crop -> landmark network) in torch.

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
import math
import zipfile
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from fastforks._core.sampling import grid_sample
from fastforks.pose._runner import Forward, Runner
from fastforks.shared.tflite import TfliteNet, parse

from .params import Params

if TYPE_CHECKING:
    from pathlib import Path

    from fastforks.pose._runner import Context

STRIDES = (8, 16, 16, 16)  # fixed: reference SSD anchor strides
MAX_LOGIT = 100.0  # fixed: reference score clipping


def task_files(path: Path) -> dict[str, bytes]:
    """The members of a MediaPipe `.task` bundle (a zip of `.tflite` files and metadata)."""
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist()}


def anchor_centres(size: int, device: torch.device) -> torch.Tensor:
    """`[N, 2]` anchor centres in 0..1: per stride group the cell centres, row-major, each repeated for its anchors."""
    out = []
    i = 0
    while i < len(STRIDES):
        j = i
        while j < len(STRIDES) and STRIDES[j] == STRIDES[i]:
            j += 1
        n = math.ceil(size / STRIDES[i])
        c = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
        y, x = torch.meshgrid(c, c, indexing="ij")
        out.append(torch.stack([x, y], -1).reshape(-1, 1, 2).expand(-1, 2 * (j - i), -1).reshape(-1, 2))
        i = j
    return torch.cat(out)


def decode(
    reg: torch.Tensor, cls: torch.Tensor, anchors: torch.Tensor, size: int, keypoints: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scores `[B, N]`, boxes `[B, N, 4]` (x0, y0, x1, y1) and keypoints `[B, N, K, 2]`, 0..1 in the network input."""
    reg = reg.float() / size
    score = cls.float()[..., 0].clamp(-MAX_LOGIT, MAX_LOGIT).sigmoid()
    centre = reg[..., :2] + anchors
    half = reg[..., 2:4] / 2
    kp = reg[..., 4 : 4 + 2 * keypoints].unflatten(-1, (keypoints, 2)) + anchors[:, None]
    return score, torch.cat([centre - half, centre + half], -1), kp


def weighted_nms(
    score: torch.Tensor, boxes: torch.Tensor, kp: torch.Tensor, threshold: float, iou: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MediaPipe's WEIGHTED suppression of one image's detections at or above `threshold` (best first), on the CPU.

    All anchors come over in one copy (a few dozen KB): filtering on the device cost a sync and a dozen launches.
    """
    rows = torch.cat([score[:, None], boxes, kp.flatten(1)], -1).float().cpu()
    idx = (rows[:, 0] >= threshold).nonzero()[:, 0]
    rows = rows[idx[rows[idx, 0].argsort(descending=True, stable=True)]]
    s, b, k = rows[:, 0], rows[:, 1:5], rows[:, 5:].unflatten(-1, tuple(kp.shape[1:]))
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt, rb = torch.maximum(b[:, None, :2], b[None, :, :2]), torch.minimum(b[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    sim = inter / (area[:, None] + area[None] - inter).clamp(min=1e-12)
    left = torch.ones(len(s), dtype=torch.bool)
    keep: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for i in range(len(s)):
        if not left[i]:
            continue
        group = left & (sim[i] > iou)
        group[i] = True
        left &= ~group
        w = s[group] / s[group].sum()
        keep.append((s[i], (b[group] * w[:, None]).sum(0), (k[group] * w[:, None, None]).sum(0)))
    if not keep:
        return s.new_zeros(0), b.new_zeros(0, 4), k.new_zeros(0, *k.shape[1:])
    return torch.stack([x[0] for x in keep]), torch.stack([x[1] for x in keep]), torch.stack([x[2] for x in keep])


def normalize_radians(a: torch.Tensor) -> torch.Tensor:
    """`a` wrapped into [-pi, pi) (MediaPipe `NormalizeRadians`)."""
    return a - 2 * math.pi * torch.floor((a + math.pi) / (2 * math.pi))


def rois(  # noqa: PLR0913
    box: torch.Tensor,
    kp: torch.Tensor,
    shape: tuple[int, int],
    *,
    start: int,
    end: int,
    target: float,
    scale: float,
    shift_y: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Landmark crops of detections in the letterbox square: centres `[N, 2]`, sides `[N]`, rotations `[N]` (pixels).

    `box` `[N, 4]` and `kp` `[N, K, 2]` are 0..1 in the detector's square input; `shape` the image's (H, W).
    DetectionsToRects (rotation from two keypoints) then RectTransformation (shift along the rotated y, `square_long`,
    `scale`).
    """
    h, w = shape
    side0 = float(max(h, w))
    to_px = box.new_tensor([side0, side0])
    off = box.new_tensor([w / 2, h / 2]) - side0 / 2

    def px(p: torch.Tensor) -> torch.Tensor:
        return p * to_px + off

    b = torch.cat([px(box[:, :2]), px(box[:, 2:])], -1)
    p0, p1 = px(kp[:, start]), px(kp[:, end])
    rot = normalize_radians(target - torch.atan2(-(p1[:, 1] - p0[:, 1]), p1[:, 0] - p0[:, 0]))
    centre, wh = (b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]
    if shift_y:
        c, s = rot.cos(), rot.sin()
        centre = centre + torch.stack([-wh[:, 1] * shift_y * s, wh[:, 1] * shift_y * c], -1)
    return centre, wh.max(-1).values * scale, rot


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


def project(lm: torch.Tensor, centre: torch.Tensor, side: torch.Tensor, rot: torch.Tensor, size: int) -> torch.Tensor:
    """Landmarks `[N, K, 3]` in crop pixels -> `[N, K, 2]` image pixels (rotated back, scaled by the crop's side)."""
    d = (lm[..., :2] / size - 0.5) * side[:, None, None]
    c, s = rot.cos()[:, None], rot.sin()[:, None]
    x = centre[:, None, 0] + c * d[..., 0] - s * d[..., 1]
    y = centre[:, None, 1] + s * d[..., 0] + c * d[..., 1]
    return torch.stack([x, y], -1)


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
        self.anchors = anchor_centres(self.detector_size, ctx.device)

    def detect(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detections of `image` `[1, 3, H, W]` in 0..1: scores `[N]`, boxes `[N, 4]`, keypoints `[N, K, 2]` (CPU)."""
        lo, hi = self.detector_range
        x = letterbox(image, self.detector_size) * (hi - lo) + lo
        reg, cls = self.det(x.to(self.dtype))
        score, box, kp = decode(reg, cls, self.anchors, self.detector_size, self.keypoints)
        p: Params = self.ctx.params
        return weighted_nms(score[0], box[0], kp[0], p.score_threshold, self.nms_iou)

    def landmarks(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw landmarks `[N, K, 3]` (crop pixels) and presence scores `[N]` of crops `[N, 3, S, S]` in 0..1."""
        raise NotImplementedError

    def __call__(self, image: torch.Tensor, boxes: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """The faces / hands in the image with their landmarks."""
        assert boxes is None  # noqa: S101 - the task API rejects boxes for one-stage families
        p: Params = self.ctx.params
        score, box, kp = self.detect(image)  # on the CPU: a handful of rows
        shape = (image.shape[-2], image.shape[-1])
        if not len(score):
            return self.empty(image)
        centre, side, rot = rois(box, kp, shape, **self.roi)  # ty: ignore[invalid-argument-type]
        crop = torch.cat([centre, side[:, None], rot[:, None], score[:, None]], 1).to(image.device)  # one copy
        centre, side, rot, score = crop[:, :2], crop[:, 2], crop[:, 3], crop[:, 4]
        crops = warp(image, centre, side, rot, self.landmark_size)
        lm, presence = self.landmarks(crops)
        keep = presence >= p.presence_threshold
        pts = project(lm.float(), centre, side, rot, self.landmark_size)[keep]
        score, presence = score[keep], presence.float()[keep]
        order = score.argsort(descending=True, stable=True)
        pts, score, presence = pts[order], score[order], presence[order]
        bbox = torch.cat([pts.amin(1), pts.amax(1)], -1)
        return {
            "keypoints": pts,
            "keypoint_scores": presence[:, None].expand(-1, pts.shape[1]).contiguous(),
            "scores": score,
            "boxes": bbox,
        }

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
