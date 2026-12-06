"""Homographies of image pairs: uncalibrated (projective) rectification and the warp of an image by a homography."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.sampling import keep_range
from fastforks.stereo.geometry.host import in_bands, torch_free

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as tf
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")

__all__ = ["rectify_uncalibrated", "warp_homography"]

_MARGIN = 0.02  # of the rectified width: smallest disparity of the matched points after the shift
_LOW = 2  # percentile of the matched disparities that is shifted to the margin
_MIN_SCALE = 0.2  # rectified / photo size: below it the projective warp stretches the photo too much
_EPIPOLE = 1.0  # epipole closer to the image centre than this many image sizes: the camera moved forward
_FOCAL = 0.85  # focal length / longest side assumed to tell which photo is on the left (a typical field of view)


def rectify_uncalibrated(
    fundamental: torch.Tensor,
    points1: torch.Tensor,
    points2: torch.Tensor,
    size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int], bool]:
    """Rectifying homographies of an uncalibrated pair from its fundamental matrix (Hartley's method, H&Z 11.12).

    The second image's epipole is turned onto the x axis (by at most 90 degrees) and sent to infinity; the first
    image's homography is the matching one that best aligns the inlier matches in x. Both are then scaled to about
    the photo's area and shifted so that the matched disparities `x_left - x_right` are positive, the smallest at
    2 % of the width. Both are mirrored if the second photo was taken left of the first; the matches alone cannot
    tell the sides apart, a typical field of view (focal length 0.85 times the longest side) decides.

    Args:
        fundamental: `[3, 3]` with `x2^T F x1 = 0` in pixels (tensor, or NumPy array: the homographies are then NumPy).
        points1: `[N, 2]` inlier pixels of image 1 (at least 8).
        points2: `[N, 2]` the matching pixels of image 2.
        size: `(height, width)` of the images (both the same).

    Returns:
        `(H1, H2, (h, w), mirrored)`: float64 `[3, 3]` from image pixels to the rectified `(h, w)` images (pixel
        centres at integers), and whether the images were mirrored.

    Raises:
        InputError: The epipole is near the image (forward motion) or the warp would distort too much.
    """
    f = np.asarray(arrays.to_numpy(fundamental), dtype=np.float64)
    x1 = _homogeneous(points1)
    x2 = _homogeneous(points2)
    h, w = size
    e2, hr2 = _epipole_to_infinity(f, size)
    ex = np.array([[0, -e2[2], e2[1]], [e2[2], 0, -e2[0]], [-e2[1], e2[0], 0]])
    h0 = hr2 @ (ex @ f + np.outer(e2, np.ones(3)))
    p1, p2 = _apply(h0, x1), _apply(hr2, x2)
    abc = np.linalg.lstsq(np.c_[p1, np.ones(len(p1))], p2[:, 0], rcond=None)[0]
    hr1 = np.array([abc, [0, 1, 0], [0, 0, 1]]) @ h0
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]], dtype=np.float64)
    orientation = []
    for m in (hr1, hr2):  # one side of the line at infinity, or the warp tears the image
        z = corners @ m[2]
        if not ((z > 0).all() or (z < 0).all()):
            msg = "the pair cannot be rectified without tearing a photo apart (forward motion or a strong turn)"
            raise InputError(msg)
        orientation.append(np.sign(np.linalg.det(m) * z[0]))  # the sign of the warp's Jacobian determinant
    if orientation[0] != orientation[1]:
        msg = (
            "the matches put the photos in mirrored orientations (a strong turn between them, or two scenes): take"
            " them closer together, of the same scene"
        )
        raise InputError(msg)
    d = _apply(hr1, x1)[:, 0] - _apply(hr2, x2)[:, 0]
    # the side of camera 2, seen in rectified image 1 (oriented: image points keep a positive w)
    side = (np.sign(corners[0] @ hr1[2]) * hr1 @ _second_centre(f, x1, x2, size))[0]
    mirrored = bool(side < 0)
    if mirrored:
        flip = np.diag([-1.0, 1.0, 1.0])
        hr1, hr2, d = flip @ hr1, flip @ hr2, -d
    box = _apply(hr1, corners)
    lo, hi = box.min(0), box.max(0)
    k = math.sqrt(w * h / max((hi - lo).prod(), 1e-12))
    if k < _MIN_SCALE:
        msg = "the rectification would stretch the photos too much (forward motion or a strong turn)"
        raise InputError(msg)
    out = (max(round((hi[1] - lo[1]) * k) + 1, 2), max(round((hi[0] - lo[0]) * k) + 1, 2))
    shift = k * np.percentile(d, _LOW) - _MARGIN * out[1]
    s1 = np.array([[k, 0, -k * lo[0]], [0, k, -k * lo[1]], [0, 0, 1]])
    s2 = s1 + np.array([[0, 0, shift], [0, 0, 0], [0, 0, 0]])
    if isinstance(fundamental, np.ndarray):
        return s1 @ hr1, s2 @ hr2, out, mirrored  # ty: ignore[invalid-return-type] - NumPy in, NumPy out
    return torch.from_numpy(s1 @ hr1), torch.from_numpy(s2 @ hr2), out, mirrored


def _epipole_to_infinity(f: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The second image's epipole and the homography that turns it onto the x axis and sends it to infinity."""
    h, w = size
    u, _, _ = np.linalg.svd(f)
    e2 = u[:, 2]  # F^T e2 = 0
    centre = np.array([[1, 0, -(w - 1) / 2], [0, 1, -(h - 1) / 2], [0, 0, 1]])
    e = centre @ e2
    angle = math.atan2(e[1] * np.sign(e[2] or 1), e[0] * np.sign(e[2] or 1))
    if angle > math.pi / 2:
        angle -= math.pi
    elif angle < -math.pi / 2:
        angle += math.pi
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    e = rot @ e  # (f, 0, ew)
    if abs(e[2]) * _EPIPOLE * max(h, w) > abs(e[0]):
        msg = "the epipole lies in or near the photo (the camera moved forward): move it sideways between the photos"
        raise InputError(msg)
    g = np.array([[1, 0, 0], [0, 1, 0], [-e[2] / e[0], 0, 1]])
    return e2, g @ rot @ centre


def _second_centre(f: np.ndarray, x1: np.ndarray, x2: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Camera 2's centre seen from camera 1 as an oriented image-1 point `K C2`, for a typical guessed `K`.

    Without intrinsics the side of camera 2 is not fixed by the matches (a turn and a principal point shift mimic a
    swap); a typical focal length and a centred principal point decide it: the decomposition of the essential
    matrix `K^T F K` that puts the most matches in front of both cameras.
    """
    h, w = size
    k = np.array([[_FOCAL * max(h, w), 0, (w - 1) / 2], [0, _FOCAL * max(h, w), (h - 1) / 2], [0, 0, 1]])
    u, _, vt = np.linalg.svd(k.T @ f @ k)
    u, vt = u * np.sign(np.linalg.det(u)), vt * np.sign(np.linalg.det(vt))
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    n1, n2 = x1 @ np.linalg.inv(k).T, x2 @ np.linalg.inv(k).T
    best, centre = -1, np.zeros(3)
    for rot in (u @ turn @ vt, u @ turn.T @ vt):
        for t in (u[:, 2], -u[:, 2]):
            a = np.stack((n1 @ rot.T, -n2), -1)  # z1 R n1 - z2 n2 = -t, per match
            z = np.linalg.solve(a.transpose(0, 2, 1) @ a, a.transpose(0, 2, 1) @ -t[:, None])[..., 0]
            front = int(((z[:, 0] > 0) & (z[:, 1] > 0)).sum())
            if front > best:
                best, centre = front, -rot.T @ t
    return k @ centre


def _homogeneous(p: torch.Tensor) -> np.ndarray:
    x = np.asarray(arrays.to_numpy(p), dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 8:  # noqa: PLR2004
        msg = f"need [N, 2] matches with N >= 8, got {x.shape}"
        raise InputError(msg)
    return np.c_[x, np.ones(len(x))]


def _apply(m: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = x @ m.T
    return y[:, :2] / y[:, 2:]


def grid_of(m: torch.Tensor, out: tuple[int, int], src: tuple[int, int], device: torch.device) -> torch.Tensor:
    """`[B, h, w, 2]` `grid_sample` grid of the source pixel `m @ p` of every output pixel `p`, `m` `[B, 3, 3]`."""
    h, w = out
    ys, xs = torch.meshgrid(  # float64 on the CPU (MPS has no float64)
        torch.arange(h, dtype=torch.float64),
        torch.arange(w, dtype=torch.float64),
        indexing="ij",
    )
    pts = torch.stack((xs, ys, torch.ones_like(xs)), -1).reshape(1, -1, 3)
    m = m.cpu().to(torch.float64).reshape(-1, 3, 3)
    q = pts @ m.transpose(1, 2)
    xy = q[..., :2] / q[..., 2:]
    norm = torch.tensor([src[1], src[0]], dtype=torch.float64)
    return ((xy + 0.5) / norm * 2 - 1).float().reshape(-1, h, w, 2).to(device)


def warp_homography(image: torch.Tensor, homography: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Warp an image (or a batch) by a homography from its pixels to the pixels of a `size` output.

    Bilinear, zeros outside the image, pixel centres at integer coordinates; plain PyTorch on the image's device. In an
    MLX process without torch, a NumPy image runs on Metal and returns NumPy (the same values as torch's CPU).

    Args:
        image: `[C, H, W]` or `[B, C, H, W]` float tensor (or NumPy array without torch).
        homography: `[3, 3]` (or `[B, 3, 3]`, one per image) from image pixels to output pixels (`x_out ~ H x`).
        size: Output `(height, width)`.

    Returns:
        The warped `[C, h, w]` (`[B, C, h, w]`) in the image's dtype; warp a ones image for the coverage mask.

    Raises:
        InputError: Shapes that do not fit.
    """
    if torch_free(image):
        return warp_host(image, np.asarray(arrays.to_numpy(homography)), size)  # ty: ignore[invalid-return-type, invalid-argument-type]
    batched = image.dim() == 4  # noqa: PLR2004
    x = image if batched else image[None]
    hom = torch.as_tensor(homography).reshape(-1, 3, 3)
    _check_warp(image, x.ndim, x.shape[0], hom.shape[0])
    grid = grid_of(torch.linalg.inv(hom.cpu().double()), size, tuple(x.shape[-2:]), x.device)  # ty: ignore[invalid-argument-type]
    grid = grid.expand(x.shape[0], -1, -1, -1)
    out = tf.grid_sample(x.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    out = keep_range(out, x.float()).to(x.dtype)
    return out if batched else out[0]


def _check_warp(image: object, ndim: int, images: int, homographies: int) -> None:
    batched = getattr(image, "ndim", 0) == 4  # noqa: PLR2004
    if ndim != 4 or homographies not in (1, images) or (not batched and homographies != 1):  # noqa: PLR2004
        shape = tuple(getattr(image, "shape", ()))
        msg = f"need an image [C, H, W] / [B, C, H, W] and homographies [3, 3] / [B, 3, 3], got {shape}"
        raise InputError(msg)


def grid_of_host(m: np.ndarray, out: tuple[int, int], src: tuple[int, int]) -> np.ndarray:
    """`grid_of` on NumPy: `[B, h, w, 2]` float32, the same values; row bands on the image threads."""
    h, w = out
    ms = np.asarray(m, np.float64).reshape(-1, 3, 3)
    grid = np.empty((len(ms), h, w, 2), np.float32)
    norm = np.array([src[1], src[0]], np.float64)

    def work(v0: int, v1: int) -> None:  # `in_bands` silences the division by zero of a point at infinity
        pts = np.ones((v1 - v0, w, 3))
        pts[..., 0] = np.arange(w, dtype=np.float64)
        pts[..., 1] = np.arange(v0, v1, dtype=np.float64)[:, None]
        pts = pts.reshape(1, -1, 3)
        q = pts @ ms.transpose(0, 2, 1)
        xy = q[..., :2] / q[..., 2:]
        grid[:, v0:v1] = ((xy + 0.5) / norm * 2 - 1).reshape(len(ms), v1 - v0, w, 2)

    in_bands(h, work)
    return grid


def warp_host(image: np.ndarray, homography: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`warp_homography` of a NumPy `[C, H, W]` / `[B, C, H, W]` image (floating point), on Metal."""
    batched = image.ndim == 4  # noqa: PLR2004
    x = image if batched else image[None]
    hom = np.asarray(homography, np.float64).reshape(-1, 3, 3)
    _check_warp(image, x.ndim, x.shape[0], hom.shape[0])
    if image.dtype.kind != "f":
        msg = f"need a floating-point image, got {image.dtype}"
        raise InputError(msg)
    grid = grid_of_host(np.linalg.inv(hom), size, (x.shape[-2], x.shape[-1]))
    out = _resample_host(x, grid)
    return out if batched else out[0]


def warp_and_cover_host(image: np.ndarray, homography: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, ...]:
    """`warp_host` of a `[C, H, W]` image and of one plane of ones (`[1, h, w]`: the coverage), with one grid."""
    grid = grid_of_host(np.linalg.inv(homography)[None], size, (image.shape[-2], image.shape[-1]))
    return _resample_host(image[None], grid)[0], _resample_host(np.ones_like(image[None, :1]), grid)[0]


def _resample_host(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """`[B, C, H, W]` sampled bilinearly (zeros outside, `keep_range`) at `grid` `[1 or B, h, w, 2]`."""
    from fastforks.stereo.geometry import remap_mlx  # noqa: PLC0415 - needs mlx

    b, c, height, width = x.shape
    source = np.ascontiguousarray(x, np.float32)
    limits = (min(float(np.min(source)), 0.0), max(float(np.max(source)), 0.0))  # `keep_range`
    planes = source.reshape(b * c, height, width, 1)  # a plane per image channel, an image's planes on its grid
    out = remap_mlx.resample(planes, grid, limits, align_corners=False)
    return out.reshape(b, c, *grid.shape[1:3]).astype(x.dtype, copy=False)
