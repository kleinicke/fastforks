"""MediaPipe's landmarker pipeline in NumPy (`blaze.py`'s anchors, decoding, NMS, crops and projection): no PyTorch."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["anchor_centres", "decode", "letterbox", "project", "rois", "warp", "weighted_nms"]

STRIDES = (8, 16, 16, 16)  # fixed: reference SSD anchor strides
MAX_LOGIT = 100.0  # fixed: reference score clipping


def anchor_centres(size: int) -> np.ndarray:
    """`[N, 2]` anchor centres in 0..1: per stride group the cell centres, row-major, each repeated for its anchors."""
    out = []
    i = 0
    while i < len(STRIDES):
        j = i
        while j < len(STRIDES) and STRIDES[j] == STRIDES[i]:
            j += 1
        n = math.ceil(size / STRIDES[i])
        c = (np.arange(n, dtype=np.float32) + 0.5) / n
        y, x = np.meshgrid(c, c, indexing="ij")
        grid = np.stack([x, y], -1).reshape(-1, 1, 2)
        out.append(np.broadcast_to(grid, (grid.shape[0], 2 * (j - i), 2)).reshape(-1, 2))
        i = j
    return np.concatenate(out).astype(np.float32)


def decode(  # noqa: PLR0913, PLR0917
    reg: np.ndarray, cls: np.ndarray, anchors: np.ndarray, size: int, keypoints: int, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The detections at or above `threshold` in one image's `reg` `[A, C]` and `cls` `[A, 1]` (A anchors).

    Scores `[N]`, boxes `[N, 4]` (x0, y0, x1, y1) and keypoints `[N, K, 2]`, 0..1 in the network input.
    """
    logit = np.clip(cls[:, 0].astype(np.float64), -MAX_LOGIT, MAX_LOGIT)
    score = (1 / (1 + np.exp(-logit))).astype(np.float32)
    rows = np.flatnonzero(score >= threshold)  # a handful of the ~1000 anchors
    reg, anchors = reg[rows].astype(np.float32) / size, anchors[rows]
    centre, half = reg[:, :2] + anchors, reg[:, 2:4] / 2
    kp = reg[:, 4 : 4 + 2 * keypoints].reshape(-1, keypoints, 2) + anchors[:, None]
    return score[rows], np.concatenate([centre - half, centre + half], -1), kp


def weighted_nms(
    score: np.ndarray, boxes: np.ndarray, kp: np.ndarray, iou: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MediaPipe's WEIGHTED suppression of one image's detections (best first)."""
    order = np.argsort(-score, kind="stable")
    s, b, k = score[order], boxes[order], kp[order]
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt, rb = np.maximum(b[:, None, :2], b[None, :, :2]), np.minimum(b[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.maximum(rb - lt, 0), -1)
    sim = inter / np.maximum(area[:, None] + area[None] - inter, 1e-12)
    left = np.ones(len(s), bool)
    keep: list[tuple[np.float32, np.ndarray, np.ndarray]] = []
    for i in range(len(s)):
        if not left[i]:
            continue
        group = left & (sim[i] > iou)
        group[i] = True
        left &= ~group
        w = s[group] / s[group].sum()
        keep.append((s[i], (b[group] * w[:, None]).sum(0), (k[group] * w[:, None, None]).sum(0)))
    if not keep:
        return np.zeros(0, np.float32), np.zeros((0, 4), np.float32), np.zeros((0, *kp.shape[1:]), np.float32)
    return (
        np.stack([x[0] for x in keep]).astype(np.float32),
        np.stack([x[1] for x in keep]).astype(np.float32),
        np.stack([x[2] for x in keep]).astype(np.float32),
    )


def normalize_radians(a: np.ndarray) -> np.ndarray:
    """`a` wrapped into [-pi, pi) (MediaPipe `NormalizeRadians`)."""
    return a - 2 * math.pi * np.floor((a + math.pi) / (2 * math.pi))


def rois(  # noqa: PLR0913
    box: np.ndarray,
    kp: np.ndarray,
    shape: tuple[int, int],
    *,
    start: int,
    end: int,
    target: float,
    scale: float,
    shift_y: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Landmark crops of detections in the letterbox square: centres `[N, 2]`, sides `[N]`, rotations `[N]` (pixels)."""
    h, w = shape
    side0 = float(max(h, w))
    off = np.array([w / 2, h / 2], np.float32) - side0 / 2

    def px(p: np.ndarray) -> np.ndarray:
        return p * np.float32(side0) + off

    b = np.concatenate([px(box[:, :2]), px(box[:, 2:])], -1)
    p0, p1 = px(kp[:, start]), px(kp[:, end])
    rot = normalize_radians(target - np.arctan2(-(p1[:, 1] - p0[:, 1]), p1[:, 0] - p0[:, 0])).astype(np.float32)
    centre, wh = (b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]
    if shift_y:
        c, s = np.cos(rot), np.sin(rot)
        centre = centre + np.stack([-wh[:, 1] * shift_y * s, wh[:, 1] * shift_y * c], -1)
    return centre.astype(np.float32), (wh.max(-1) * scale).astype(np.float32), rot


def warp(  # noqa: PLR0913, PLR0917
    image: np.ndarray, centre: np.ndarray, side: np.ndarray, rot: np.ndarray, out: int, padding: str = "border"
) -> np.ndarray:
    """Crops `[N, 3, out, out]` of `image` `[1, 3, H, W]`: squares of `side` px at `centre`, rotated by `rot`.

    Bilinear (`F.grid_sample`, align_corners): outside the image the nearest edge pixel (`"border"`) or zero
    (`"zeros"`).
    """
    img = np.asarray(image[0], np.float32)
    ch, h, w = img.shape
    if not len(side):
        return np.zeros((0, ch, out, out), np.float32)
    t = np.arange(out, dtype=np.float32) / out - 0.5
    dy, dx = np.meshgrid(t, t, indexing="ij")
    dx, dy = dx[None] * side[:, None, None], dy[None] * side[:, None, None]
    c, s = np.cos(rot)[:, None, None], np.sin(rot)[:, None, None]
    x = centre[:, 0, None, None] + c * dx - s * dy
    y = centre[:, 1, None, None] + s * dx + c * dy
    if padding == "border":
        x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    # The pixels the taps read, as a window `[rh, rw, C]` of the image with one row per pixel (zero outside the image:
    # a tap there is zero), so each tap is one row gather; a pixel read by no tap is never copied.
    lo_x, hi_x = int(np.clip(x0.min(), -1, w)), int(np.clip(x0.max() + 1, -1, w))
    lo_y, hi_y = int(np.clip(y0.min(), -1, h)), int(np.clip(y0.max() + 1, -1, h))
    rw = hi_x - lo_x + 1
    win = np.zeros((hi_y - lo_y + 1, rw, ch), np.float32)
    ax0, ax1, ay0, ay1 = max(lo_x, 0), min(hi_x + 1, w), max(lo_y, 0), min(hi_y + 1, h)
    if ax0 < ax1 and ay0 < ay1:
        win[ay0 - lo_y : ay1 - lo_y, ax0 - lo_x : ax1 - lo_x] = img[:, ay0:ay1, ax0:ax1].transpose(1, 2, 0)
    rows = win.reshape(-1, ch)
    xl, xh = np.clip(x0, lo_x, hi_x) - lo_x, np.clip(x0 + 1, lo_x, hi_x) - lo_x
    yl, yh = (np.clip(y0, lo_y, hi_y) - lo_y) * rw, (np.clip(y0 + 1, lo_y, hi_y) - lo_y) * rw
    # one weight per value (channels last), so the products run over long inner loops; same operations and order
    omx, omy, fx, fy = (np.repeat(v[..., None], ch, axis=-1) for v in (1 - fx, 1 - fy, fx, fy))
    top = np.take(rows, yl + xl, axis=0)
    top *= omx
    top += np.take(rows, yl + xh, axis=0) * fx
    bottom = np.take(rows, yh + xl, axis=0)
    bottom *= omx
    bottom += np.take(rows, yh + xh, axis=0) * fx
    top *= omy
    bottom *= fy
    top += bottom
    return np.ascontiguousarray(top.transpose(0, 3, 1, 2))


def letterbox(image: np.ndarray, size: int) -> np.ndarray:
    """The detector input `[1, 3, size, size]` of `image` `[1, 3, H, W]`: the centred square, zero padded."""
    h, w = image.shape[-2:]
    centre = np.array([[w / 2, h / 2]], np.float32)
    return warp(image, centre, np.array([max(h, w)], np.float32), np.zeros(1, np.float32), size, "zeros")


def project(lm: np.ndarray, centre: np.ndarray, side: np.ndarray, rot: np.ndarray, size: int) -> np.ndarray:
    """Landmarks `[N, K, 3]` in crop pixels -> `[N, K, 2]` image pixels (rotated back, scaled by the crop's side)."""
    d = (lm[..., :2] / size - 0.5) * side[:, None, None]
    c, s = np.cos(rot)[:, None], np.sin(rot)[:, None]
    x = centre[:, None, 0] + c * d[..., 0] - s * d[..., 1]
    y = centre[:, None, 1] + s * d[..., 0] + c * d[..., 1]
    return np.stack([x, y], -1).astype(np.float32)


def people(  # noqa: PLR0913 - the last step of both runners
    score: np.ndarray,
    lm: np.ndarray,
    presence: np.ndarray,
    extras: dict[str, np.ndarray],
    *,
    centre: np.ndarray,
    side: np.ndarray,
    rot: np.ndarray,
    size: int,
    threshold: float,
) -> dict[str, np.ndarray]:
    """The runner's outputs: the crops with a hand / face in them, by falling detector score; `extras` per crop."""
    keep = np.flatnonzero(presence >= threshold)
    keep = keep[np.argsort(-score[keep], kind="stable")]
    pts = project(lm[keep], centre[keep], side[keep], rot[keep], size)
    return {
        "keypoints": pts,
        "keypoint_scores": np.repeat(presence[keep, None], pts.shape[1], 1),
        "scores": score[keep],
        "boxes": np.concatenate([pts.min(1), pts.max(1)], -1),
        **{name: v[keep] for name, v in extras.items()},
    }


def nobody(points: int, extra_shapes: Mapping[str, tuple[int, ...]]) -> dict[str, np.ndarray]:
    """`people` without any."""
    shapes = {"keypoints": (points, 2), "keypoint_scores": (points,), "scores": (), "boxes": (4,), **extra_shapes}
    return {name: np.zeros((0, *shape), np.float32) for name, shape in shapes.items()}
