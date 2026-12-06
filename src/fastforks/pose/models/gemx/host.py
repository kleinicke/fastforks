"""GEM-X Body Pose's host arithmetic in NumPy: square crops, the default camera and the crop camera's decode.

Adapted from `NVlabs/GEM-X` at 4aef1452e5df171deff4f293c08e643eb450981e (Apache-2.0, NVIDIA CORPORATION &
AFFILIATES): `gem/pose/data/crop.py` (the "pose" crop), `common/detectors/tracks.py` (`square_crops`),
`conditioning/cliff.py` and `common/camera.py` (`compute_transl_full_cam`). Changed: NumPy; the crop's
`cv2.warpAffine` is computed here with OpenCV 4.10's fixed-point bilinear grid (upstream allows OpenCV 4.10 to 4.x;
OpenCV 5 interpolates in float). Equal to OpenCV 4.10.0 on 1500 random squares of noise images (Mac, arm64).
"""

from __future__ import annotations

import numpy as np

SIZE = 256  # fixed: the crop's side in pixels
ENLARGE = 1.2  # fixed: upstream's margin around a person box
ASPECT = 0.75  # fixed: width / height of the fitted person box
MIN_SIDE = 1.0  # fixed: pixels; an empty box would give an infinite crop scale (upstream divides by 0)
JOINTS = 77  # SOMA's public joints without the virtual root
IDENTITY = 128  # identity coefficients
SCALES = 57  # the global scale and 56 bone scales
CHUNK = 8  # fixed: people per network call (memory bound)
MEAN = np.array((0.485, 0.456, 0.406), np.float32)
STD = np.array((0.229, 0.224, 0.225), np.float32)
_AB = 1024  # fixed: OpenCV's AB_SCALE (10 bits)
_TAB = 32  # fixed: OpenCV's INTER_TAB_SIZE (5 bits)


def square_boxes(boxes: np.ndarray) -> np.ndarray:
    """Person boxes `[B, 4]` x0, y0, x1, y1 -> upstream's squares `[B, 3]` (centre x, centre y, side)."""
    b = np.asarray(boxes, np.float32)
    wh = b[:, 2:] - b[:, :2]
    side = np.maximum(wh[:, 1], wh[:, 0] / np.float32(ASPECT)) * np.float32(ENLARGE)
    side = np.maximum(side, np.float32(MIN_SIDE))
    return np.concatenate(((b[:, :2] + b[:, 2:]) / np.float32(2), side[:, None]), 1)


def cameras(width: int, height: int, count: int, given: np.ndarray | None = None) -> np.ndarray:
    """The camera `[count, 3, 3]` of every person.

    `given` `[3, 3]` (the call's `intrinsics=`), else upstream's for an uncalibrated image: focal = longer side, centre
    in the middle.
    """
    if given is None:
        given = np.eye(3, dtype=np.float32)
        given[0, 0] = given[1, 1] = max(width, height)
        given[0, 2], given[1, 2] = width / 2, height / 2
    return np.broadcast_to(np.asarray(given, np.float32), (count, 3, 3)).copy()


def _axes(box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Source coordinates (x, y) in 1/32 pixel of the crop's columns and rows for one square `[3]`.

    `cv2.warpAffine` of upstream's float32 forward matrix: inverted in float64; a column's offset and step are rounded
    to 1/1024 separately, a row's coordinate once (both half to even), then both to 1/32.
    """
    cx, cy, side = (float(v) for v in box)
    scale = float(np.float32(SIZE / side))
    step = 1.0 / scale
    x0, y0 = (-step * float(np.float32(SIZE / 2 - c * SIZE / side)) for c in (cx, cy))
    i = np.arange(SIZE, dtype=np.float64)
    columns = np.rint(x0 * _AB) + np.rint(step * i * _AB)
    rows = np.rint((step * i + y0) * _AB)
    x, y = (np.floor((q + _AB // _TAB // 2) / (_AB // _TAB)).astype(np.int64) for q in (columns, rows))
    return x, y


def crop(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """The crop `[SIZE, SIZE, 3]` uint8 of a uint8 RGB image for one square `[3]`; outside the image is 0."""
    height, width = image.shape[:2]
    x, y = _axes(box)
    x0, fx = np.divmod(x, _TAB)
    y0, fy = np.divmod(y, _TAB)
    out = np.zeros((SIZE, SIZE, 3), np.int64)
    for dy, ty in ((0, _TAB - fy), (1, fy)):
        yy = y0 + dy
        wy = ty * ((yy >= 0) & (yy < height))
        rows = np.clip(yy, 0, height - 1)
        for dx, tx in ((0, _TAB - fx), (1, fx)):
            xx = x0 + dx
            wx = tx * ((xx >= 0) & (xx < width))
            tap = image[rows[:, None], np.clip(xx, 0, width - 1)[None, :]].astype(np.int64)
            out += tap * (wy[:, None] * wx[None, :])[..., None]
    return ((out + _TAB * _TAB // 2) // (_TAB * _TAB)).astype(np.uint8)


def prepare(image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Normalised crops `[B, 3, SIZE, SIZE]` float32 of a uint8 RGB image for squares `[B, 3]`."""
    crops = np.stack([crop(image, b) for b in boxes]).astype(np.float32)
    crops = (crops / np.float32(255) - MEAN) / STD
    return np.ascontiguousarray(crops.transpose(0, 3, 1, 2))


def cliff_features(squares: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Squares `[B, 3]` and intrinsics `[B, 3, 3]` -> centre offset and side over fx `[B, 3]` (float32)."""
    offset = np.concatenate((squares[:, :2] - intrinsics[:, :2, 2], squares[:, 2:]), 1)
    return (offset / intrinsics[:, :1, 0]).astype(np.float32)


def translation(camera: np.ndarray, squares: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Crop camera `[B, 3]` [s, tx, ty] -> the body's translation in the image's camera, in metres."""
    sb = camera[:, 0] * squares[:, 2] + np.float32(1e-9)
    xy = camera[:, 1:] + 2 * (squares[:, :2] - intrinsics[:, :2, 2]) / sb[:, None]
    return np.concatenate((xy, (2 * intrinsics[:, 0, 0] / sb)[:, None]), 1).astype(np.float32)


def frame(image: np.ndarray) -> np.ndarray:
    """The uint8 RGB image `[H, W, 3]` of an input `[1, 3, H, W]` float32 in [0, 1]."""
    pixels = np.clip(np.rint(image[0] * np.float32(255)), 0, 255)
    return np.ascontiguousarray(pixels.astype(np.uint8).transpose(1, 2, 0))


def project(points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Pixels `[B, J, 2]` of camera-frame points `[B, J, 3]` through pinhole cameras `[B, 3, 3]`."""
    p = points @ np.swapaxes(intrinsics, 1, 2)
    return p[..., :2] / p[..., 2:]


def mesh_shapes(vertices: int) -> dict[str, tuple[int, ...]]:
    """The per-person shape of every mesh output."""
    return {
        "keypoints_3d": (JOINTS, 3),
        "vertices": (vertices, 3),
        "translation": (3,),
        "focal": (),
        "local_rotations": (JOINTS, 3, 3),
        "shape_params": (IDENTITY,),
        "scale_params": (SCALES,),
    }


def people(joints: np.ndarray, translation: np.ndarray, intrinsics: np.ndarray) -> dict[str, np.ndarray]:
    """The outputs the camera gives: `keypoints` of joints `[B, 77, 3]` placed at `translation`, `focal` and scores."""
    count = joints.shape[0]
    return {
        "keypoints": project(joints + translation[:, None], intrinsics),
        "keypoint_scores": np.ones((count, JOINTS), np.float32),
        "scores": np.ones(count, np.float32),
        "translation": translation,
        "focal": intrinsics[:, 0, 0].copy(),
    }
