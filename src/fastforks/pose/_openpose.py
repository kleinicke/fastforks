"""OpenPose's body layout and picture from COCO keypoints: the input of pose ControlNets."""

from __future__ import annotations

import colorsys
import math
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw

from fastforks._core.labels import label_set

if TYPE_CHECKING:
    from collections.abc import Sequence

# OpenPose BODY_18 (COCO-18) from COCO-17: nose, neck (between the shoulders), right arm, left arm, right leg,
# left leg, right / left eye, right / left ear
BODY_18 = (0, -1, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3)
WHOLEBODY = 133  # COCO-WholeBody: body 0-16, feet 17-22, face 23-90, left hand 91-111, right hand 112-132

# OpenPose BODY_18 limbs (1-based in the original), colours and the hand skeleton
_LIMBS = [(2, 3), (2, 6), (3, 4), (4, 5), (6, 7), (7, 8), (2, 9), (9, 10), (10, 11), (2, 12), (12, 13),
          (13, 14), (2, 1),
          (1, 15), (15, 17), (1, 16), (16, 18)]  # fmt: skip
_COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
           (0, 255, 85),
           (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
           (255, 0, 255), (255, 0, 170), (255, 0, 85)]  # fmt: skip
_HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13),
         (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]  # fmt: skip


def has_body(names: Sequence[str]) -> bool:
    """Whether a model's keypoints start with the 17 COCO body points."""
    return tuple(names[:17]) == label_set("coco-keypoints-17")


def draw_pose(  # noqa: C901, PLR0912, PLR0913 - body, hands and face of one picture
    xy: np.ndarray, c: np.ndarray, size: tuple[int, int], *, body: bool, hands: bool, face: bool, thr: float
) -> np.ndarray:
    """The picture pose ControlNets are trained on, `[H, W, 3]` uint8 on black, with controlnet_aux's fixed widths.

    Args:
        xy: `[P, K, 2]` pixels of the output image; the first 17 are the COCO body points (`has_body`).
        c: `[P, K]` scores.
        size: `(H, W)`.
        body: Draw the body: 17 limbs and 18 joints, the neck between the shoulders.
        hands: Draw both hands (`K` = 133).
        face: Draw the face (`K` = 133).
        thr: Minimum score of a drawn point; a limb needs both ends.
    """
    h, w = size
    canvas = Image.new("RGB", (w, h))
    dr = ImageDraw.Draw(canvas)
    for kp, sc in zip(xy, c, strict=True):
        order = [max(k, 0) for k in BODY_18]
        b, bs = kp[order].copy(), sc[order].copy()
        b[1], bs[1] = (kp[5] + kp[6]) / 2, min(sc[5], sc[6])
        if body:
            for (i, j), col in zip(_LIMBS, _COLORS, strict=False):
                if bs[i - 1] < thr or bs[j - 1] < thr:
                    continue
                (x0, y0), (x1, y1) = b[i - 1], b[j - 1]
                length = math.hypot(x1 - x0, y1 - y0)
                ang = math.atan2(y1 - y0, x1 - x0)
                ca, sa = math.cos(ang), math.sin(ang)
                pts = []
                for t in np.linspace(0, 2 * math.pi, 24, endpoint=False):  # ellipse (length / 2, 4) around the midpoint
                    ex, ey = length / 2 * math.cos(t), 4 * math.sin(t)
                    pts.append(((x0 + x1) / 2 + ex * ca - ey * sa, (y0 + y1) / 2 + ex * sa + ey * ca))
                dr.polygon(pts, fill=tuple(int(v * 0.6) for v in col))
            for k in range(18):
                if bs[k] >= thr:
                    x, y = b[k]
                    dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=_COLORS[k])
        if hands:
            for sl in (slice(91, 112), slice(112, 133)):
                p, s = kp[sl], sc[sl]
                for e, (i, j) in enumerate(_HAND):
                    if s[i] >= thr and s[j] >= thr:
                        r, g, bl = colorsys.hsv_to_rgb(e / len(_HAND), 1, 1)
                        dr.line([tuple(p[i]), tuple(p[j])], fill=(int(r * 255), int(g * 255), int(bl * 255)), width=2)
                for k in range(21):
                    if s[k] >= thr:
                        x, y = p[k]
                        dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(0, 0, 255))
        if face:
            for k in range(23, 91):
                if sc[k] >= thr:
                    x, y = kp[k]
                    dr.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 255, 255))
    return np.asarray(canvas)
