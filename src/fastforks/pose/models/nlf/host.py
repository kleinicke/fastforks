"""NLF's constants, checkpoint key names and geometry in NumPy (no torch).

The geometry is the crop cameras before the network and the absolute pose after it.

Adapted from `isarandi/nlf` at 29046738a8101c15dc366ab45945b45e40debf17 (MIT, István Sárándi):
`nlf/pt/multiperson/multiperson_model.py` and `warping.py`, `nlf/pt/ptu3d.py` and `nlf/pt/models/nlf_model.py` /
`util.py` (`reconstruct_absolute`, `reconstruct_ref_fullpersp`). Changed: no lens distortion, no test-time
augmentation, one box rule, NumPy. Float32 as upstream, except the rotation back into the camera (float64).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

SIZE = 384  # fixed: crop side
STRIDE = 32  # fixed: output stride; the output grid is centred
SPAN = (SIZE - 1) - (SIZE - 1) % STRIDE  # pixels between the first and the last output position
BOX_METRES = 2.2  # fixed: side of the metric volume
FIELD_OF_VIEW = 55.0  # fixed: upstream's assumed field of view of the image's longer side, degrees
GAMMA = 0.8  # fixed: upstream's single augmentation (the mean of 0.6 and 1.0)
DISPLAY_GAMMA = 2.2  # fixed
POINTS = 24  # fixed: the SMPL joints
LEVELS = 3  # fixed: image pyramid levels the crops are sampled from
MAX_UNCERTAINTY = 0.3  # fixed: points above it do not place the person
UNCERTAINTY_FACTOR = 3.0  # fixed: upstream's final factor
BORDER = 0.6  # fixed: fraction of a stride inside the crop within which the 2D position is trusted
WEIGHT_2D = 0.5  # fixed: share of the back-projected 2D position inside the crop
MIN_DEPTH = 0.1  # fixed
REGULARISER = 1e-4  # fixed: of the translation's normal equations
WIDTH = 1280  # fixed: backbone channels
LINK = 512  # fixed: head channels
FEATURES = LINK  # fixed: the field predicts one 512-vector and a bias per output map
DEPTH = 8  # fixed: heatmap depth bins
MAPS = DEPTH + 2  # fixed: uncertainty, metric xy, then the volume
POSENC = 1024  # fixed: Laplacian eigenfunctions the field predicts
FOURIER = 256  # fixed: learnable Fourier frequencies
GPS_HIDDEN = 2048  # fixed
FIELD_HIDDEN = 384  # fixed
STEM = 32  # fixed
# (fused, expansion, stride, in, out, blocks): torchvision's efficientnet_v2_l
STAGES = (
    (True, 1, 1, 32, 32, 4),
    (True, 4, 2, 32, 64, 7),
    (True, 4, 2, 64, 96, 7),
    (False, 4, 2, 96, 192, 10),
    (False, 6, 1, 192, 224, 19),
    (False, 6, 2, 224, 384, 25),
    (False, 6, 1, 384, 640, 7),
)
SHIFTED_STAGE = 5  # fixed: the stride-2 convolution of this stage pads bottom and right only (centred output stride)
UNCERTAINTY_BIAS = 0.001  # fixed: upstream's uncert_bias2
EIGEN_SCALE = 0.1  # fixed: upstream's scale of the predicted eigenfunctions


def backbone_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """The checkpoint's backbone and head entries with `Network`'s key names."""
    out = {}
    for key, value in state.items():
        if key.startswith("backbone.1."):
            out["features." + key.removeprefix("backbone.1.")] = value
        elif key.startswith("heatmap_head.layer."):
            out["head." + key.removeprefix("heatmap_head.layer.")] = value
    return out


def field_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """The checkpoint's field entries with `Field`'s key names."""
    names = {
        "gps_net.learnable_fourier.linear.": "fourier.",
        "gps_net.mlp.": "encoding.",
        "pred_mlp.": "predictor.",
    }
    out = {}
    for key, value in state.items():
        tail = key.removeprefix("heatmap_head.weight_field.")
        for old, new in names.items():
            if tail != key and tail.startswith(old):
                out[new + tail.removeprefix(old)] = value
    return out


class Crops(NamedTuple):
    """The virtual cameras of `P` person crops."""

    homographies: np.ndarray  # [P, 3, 3] float32: crop pixel -> pixel of its pyramid level
    levels: np.ndarray  # [P] int64: the pyramid level each crop is sampled from
    intrinsics: np.ndarray  # [P, 3, 3] float32: of the crop camera
    rotations: np.ndarray  # [P, 3, 3] float32: image camera -> crop camera


def focal_length(width: int, height: int) -> np.float32:
    """The focal length in pixels that `FIELD_OF_VIEW` gives the longer side."""
    angle = np.float32(FIELD_OF_VIEW) * np.float32(np.pi / 180)
    return np.float32(max(width, height)) / (np.tan(angle / 2) * np.float32(2))


def default_intrinsics(width: int, height: int) -> np.ndarray:
    """`[3, 3]` float32 pinhole camera of an image, principal point in its centre."""
    f = focal_length(width, height)
    return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]], np.float32)


def _homogeneous(x: np.ndarray) -> np.ndarray:
    return np.concatenate((x, np.ones_like(x[..., :1])), -1)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _look_at(forward: np.ndarray) -> np.ndarray:
    """Rotations `[P, 3, 3]` that turn the camera towards `forward` `[P, 3]`, keeping the image's up direction."""
    z = _unit(forward)
    up = np.broadcast_to(np.array([0, -1, 0], np.float32), z.shape)
    x = np.cross(z, up)
    straight = np.linalg.norm(x, axis=-1, keepdims=True) == 0  # looking straight up or down
    x = np.where(straight, np.stack((z[:, 2], np.zeros_like(z[:, 0]), -z[:, 0]), -1), x)
    x = _unit(x)
    return np.stack((x, np.cross(z, x), z), 1).astype(np.float32)


def crop_cameras(boxes: np.ndarray, width: int, height: int) -> Crops:
    """The crop cameras of person boxes `[P, 4]` `(x0, y0, x1, y1)`: turned to the box centre, zoomed to its size."""
    boxes = boxes.astype(np.float32)
    x, y = boxes[:, 0], boxes[:, 1]
    w, h = boxes[:, 2] - x, boxes[:, 3] - y
    cx, cy = x + w / 2, y + h / 2
    centre = np.stack((cx, cy), 1)
    sides = np.stack(
        (np.stack((cx, y), 1), np.stack((x + w, cy), 1), np.stack((cx, y + h), 1), np.stack((x, cy), 1)), 1
    )
    camera = default_intrinsics(width, height)
    inverse = np.linalg.inv(camera)
    rotations = _look_at(_homogeneous(centre) @ inverse.T)
    sides = _homogeneous(sides) @ inverse.T
    turned = sides @ np.swapaxes(camera @ rotations, 1, 2)
    turned = turned[..., :2] / turned[..., 2:]
    extent = np.maximum(
        np.linalg.norm(turned[:, 0] - turned[:, 2], axis=-1), np.linalg.norm(turned[:, 1] - turned[:, 3], axis=-1)
    )
    scales = np.float32(SIZE) / np.maximum(extent, np.float32(1e-6))  # an empty box zooms far, not to infinity
    intrinsics = np.zeros((len(boxes), 3, 3), np.float32)
    intrinsics[:, :2, :2] = camera[:2, :2] * scales[:, None, None]
    intrinsics[:, :2, 2] = SIZE / 2
    intrinsics[:, 2, 2] = 1
    levels = np.clip(np.floor(-np.log2(scales)), 0, LEVELS - 1).astype(np.int64)
    # the pyramid never goes below one pixel: tiny images stop at a lower level
    levels = np.minimum(levels, max(0, int(np.log2(max(1, min(width, height)))) - 1))
    shrink = (0.5**levels).astype(np.float32)
    to_level = np.zeros((len(boxes), 3, 3), np.float32)
    to_level[:, 0, 0] = to_level[:, 1, 1] = shrink
    to_level[:, :2, 2] = ((shrink - 1) / 2)[:, None]
    to_level[:, 2, 2] = 1
    homographies = to_level @ camera @ np.linalg.inv(intrinsics @ rotations)
    return Crops(homographies.astype(np.float32), levels, intrinsics, rotations)


def _normalise(x: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`x` `[N, P, 2]` over the root of its squared sum per valid point -> (scale `[N, 1]`, `x / scale` flattened)."""
    count = valid.sum(1, keepdims=True, dtype=np.float32)
    total = np.where(valid[..., None], x * x, 0).sum((1, 2), dtype=np.float32)[:, None]
    mean = np.where(count > 0, total / np.maximum(count, 1), 0).astype(np.float32)
    scale = np.sqrt(mean + np.float32(1e-10))
    return scale, (x / scale[:, None]).reshape(len(x), -1)


def _translation(normalised: np.ndarray, relative: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The translation `[N, 3]` that makes the points `relative` project onto `normalised` image coordinates."""
    n, points, _ = normalised.shape
    scale_2d, r2d = _normalise(normalised, valid)
    offset = normalised * relative[..., 2:] - relative[..., :2]
    scale_offset, b = _normalise(offset, valid)
    eye = np.broadcast_to(np.tile(np.eye(2, dtype=np.float32), (points, 1)), (n, 2 * points, 2))
    a = np.concatenate((eye, -r2d[..., None]), 2)
    weights = np.repeat(valid.astype(np.float32) + np.float32(1e-8), 2, axis=1)
    weighted = np.swapaxes(weights[..., None] * a, 1, 2)
    gram = weighted @ a + np.float32(REGULARISER) * np.eye(3, dtype=np.float32)
    solved = np.linalg.solve(gram, weighted @ b[..., None])[..., 0]
    return np.concatenate((solved[:, :2] * scale_offset, solved[:, 2:] * (scale_offset / scale_2d)), 1)


def absolute(pixels: np.ndarray, points: np.ndarray, uncertainty: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """The decoded heatmaps -> points `[N, P, 3]` in each crop camera, in metres.

    Args:
        pixels: `[N, P, 2]` 2D positions in crop pixels.
        points: `[N, P, 3]` metric positions up to a translation.
        uncertainty: `[N, P]` before the final factor.
        intrinsics: `[N, 3, 3]` of the crops.
    """
    normalised = (_homogeneous(pixels) @ np.swapaxes(np.linalg.inv(intrinsics), 1, 2))[..., :2]
    valid = np.all((pixels >= STRIDE) & (pixels <= SIZE - STRIDE), -1) & (uncertainty < MAX_UNCERTAINTY)
    shift = _translation(normalised, points, valid)[:, None]
    from_3d = points + shift
    from_2d = _homogeneous(normalised) * (points[..., 2] + shift[..., 2])[..., None]
    from_2d = np.float32(WEIGHT_2D) * from_3d + np.float32(1 - WEIGHT_2D) * from_2d
    depth = np.maximum(from_3d[..., 2:], np.float32(MIN_DEPTH))
    seen = (from_3d / depth) @ np.swapaxes(intrinsics[:, :2], 1, 2)
    margin = np.float32(STRIDE * BORDER)
    inside = np.all((seen >= margin) & (seen <= SIZE - margin), -1) & (from_3d[..., 2] > 0.001)  # noqa: PLR2004
    return np.where(inside[..., None], from_2d, from_3d).astype(np.float32)


def people(  # noqa: PLR0913, PLR0917 - the decoded arrays and the image
    pixels: np.ndarray, points: np.ndarray, uncertainty: np.ndarray, crops: Crops, width: int, height: int
) -> dict[str, np.ndarray]:
    """The task outputs of the decoded crops (`net.Crops` as NumPy arrays) in the image's camera."""
    placed = absolute(pixels, points, uncertainty, crops.intrinsics).astype(np.float64)
    camera = default_intrinsics(width, height)
    placed = (placed @ crops.rotations.astype(np.float64)).astype(np.float32)  # back into the image camera
    projected = _homogeneous(placed[..., :2] / placed[..., 2:]) @ camera[:2].T
    uncertainty = (uncertainty * np.float32(UNCERTAINTY_FACTOR)).astype(np.float32)
    scores = np.exp(-uncertainty)
    return {
        "keypoints": projected.astype(np.float32),
        "keypoint_scores": scores,
        "scores": scores.mean(1),
        "keypoints_3d": placed - placed[:, :1],
        "translation": placed[:, 0].copy(),
        "focal": np.full(len(placed), camera[0, 0], np.float32),
        "keypoint_uncertainties": uncertainty,
    }


def extra_shapes() -> dict[str, tuple[int, ...]]:
    """The per-person shape of every output beyond keypoints and scores."""
    return {"keypoints_3d": (POINTS, 3), "translation": (3,), "focal": (), "keypoint_uncertainties": (POINTS,)}


def exponent() -> float:
    """The power applied to the sampled crops, in float16 as upstream computes it."""
    return float(np.float16(float(np.float16(GAMMA)) / DISPLAY_GAMMA))
