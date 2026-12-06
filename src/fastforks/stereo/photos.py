"""Depth from two ordinary photos (`stereo.from_photos`): matching, relative pose, rectification, a stereo network."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.image import to_rgb_pair
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks.stereo.calibrated import StereoResult, plain_result, views_to_numpy
from fastforks.stereo.geometry.cameras import Camera, camera
from fastforks.stereo.geometry.homography import (
    grid_of,
    grid_of_host,
    rectify_uncalibrated,
    warp_and_cover_host,
    warp_homography,
    warp_host,
)
from fastforks.stereo.geometry.rig import StereoRig

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
    from fastforks.matching import MatchingModel, VerifiedMatches
    from fastforks.stereo._api import StereoModel
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["PhotoStereo", "from_photos"]

DEFAULT_MODEL = "raft-stereo-sceneflow"  # MIT, trained on synthetic data only, any disparity range
DEFAULT_MATCHER = "aliked-lightglue"  # Apache-2.0 / BSD-3
_MIN_INLIERS = 20


@dataclass(frozen=True)
class PhotoStereo:
    """Result of `stereo.from_photos`: the stereo maps of the first photo and how they were made.

    All maps and pixel coordinates are at the working size (the photos scaled to `max_size`, see `scale`).

    Attributes:
        stereo: The `StereoResult` of the first photo. With intrinsics: `disparity`, `depth()` (in the unit of
            `baseline`), `points()`, `save()`, holes NaN. Without: `disparity` is the projective disparity of the
            uncalibrated rectification, sampled at every pixel of the first photo (NaN outside the second view):
            nearer points of a region have larger values, but it is not proportional to inverse depth.
        image: `[3, H, W]` float32 first photo at the working size, the grid of the maps.
        matches: The verified matches (working-size pixels); `matches.geometry` is the `RelativePose` with
            intrinsics, else the `FundamentalMatrix`.
        rig: With intrinsics, the `StereoRig` that was rectified (its left camera is the photo taken on the left,
            the second one if `flipped`); else None.
        H1: Without intrinsics, `[3, 3]` float64 homography from first-photo pixels to the rectified left image.
        H2: Without intrinsics, the one of the second photo.
        rectified: Without intrinsics, the rectified `(left, right)` pair `[3, h, w]` that the model saw.
        flipped: The second photo was taken left of the first: with intrinsics the pair ran as (second, first) and
            `stereo` holds its right view, without intrinsics both images were mirrored.
        scale: Working size / photo size.

    With `outputs="numpy"` (`fastforks.set_outputs`) every array, here and in `stereo` and `matches`, is NumPy.
    """

    stereo: StereoResult
    image: torch.Tensor
    matches: VerifiedMatches
    rig: StereoRig | None = None
    H1: torch.Tensor | None = None
    H2: torch.Tensor | None = None
    rectified: tuple[torch.Tensor, torch.Tensor] | None = None
    flipped: bool = False
    scale: float = 1.0

    __repr__ = short_repr


def from_photos(  # noqa: PLR0913 - the photos, the intrinsics and the options
    first: ImageLike,
    second: ImageLike,
    *,
    k1: Camera | torch.Tensor | np.ndarray | None = None,
    k2: Camera | torch.Tensor | np.ndarray | None = None,
    baseline: float = 1.0,
    model: str | StereoModel = DEFAULT_MODEL,
    matcher: str | MatchingModel = DEFAULT_MATCHER,
    max_size: int | None = 1280,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
) -> PhotoStereo:
    """Depth (or disparity) of the first of two photos taken side by side: no rig, no rectification beforehand.

    ```python
    r = stereo.from_photos("a.jpg", "b.jpg", k1=K, baseline=0.12)  # intrinsics: metric depth, cloud
    r.stereo.depth(), r.stereo.points(), r.stereo.save("a.ply")
    r = stereo.from_photos("a.jpg", "b.jpg")  # no intrinsics: projective disparity of the first photo
    ```

    Steps: the matcher's matches are verified (`verify`: relative pose with intrinsics, fundamental matrix
    without); with intrinsics the pose becomes a `StereoRig` (translation scaled to `baseline`) that the model
    rectifies (Bouguet) and turns into depth; without, the photos are rectified by Hartley's method (homographies
    from the fundamental matrix), the model runs on the rectified pair and its disparity is sampled back into the
    first photo. Either photo may be on the left. Move the camera sideways between the photos (by about 1/30 of the
    distance to the scene) and turn it little: a forward move or a turn above 20 degrees fails or warns. Two photos
    fix the depth only up to scale: `baseline` is the distance between the two camera positions, or align the depth
    afterwards (`stereo.geometry.fit_scale_shift` against a metric mono depth or known points).

    Args:
        first: The photo whose depth is wanted (path, PIL, numpy HWC or torch CHW; one image).
        second: The other photo, same size.
        k1: Intrinsics of the first photo at its size: a `[3, 3]` matrix or a `Camera`
            (`stereo.geometry.camera`; a distorted model is undistorted by the rectification). None: uncalibrated.
        k2: Of the second photo; default `k1` (the same camera).
        baseline: Distance between the camera positions; the unit of depth and points.
        model: Stereo model id or a loaded `StereoModel` (load once for many pairs).
        matcher: Matching model id or a loaded `MatchingModel`.
        max_size: Longest side the photos are scaled down to first (None: full size); stereo networks are slow
            and their disparity range limited at phone-photo resolution.
        mode: Backend of models loaded from an id.
        device: Device of models loaded from an id (default: the best available).

    Returns:
        The `PhotoStereo`. With `fastforks.set_outputs("numpy")`, MLX models and a sparse matcher (the defaults on
        `device="mlx"`), the call runs without importing torch.

    Raises:
        InputError: Batches, photos of different sizes, too few verified matches, a forward or mostly vertical
            camera move with intrinsics, or a pair that cannot be rectified.
    """
    from fastforks import matching, stereo  # noqa: PLC0415 - the task modules import this one

    if baseline <= 0 or not math.isfinite(baseline):
        msg = f"baseline must be a positive distance, got {baseline}"
        raise InputError(msg)
    net = stereo.load(model, mode=mode, device=device) if isinstance(model, str) else model
    match = matching.load(matcher, mode=mode, device=device) if isinstance(matcher, str) else matcher
    device_ = arrays.HOST if _without_torch(net, match) else torch.device(str(net.device))
    a, b = to_rgb_pair(first, second, device_, names=("first", "second"))  # ty: ignore[invalid-argument-type]
    if a.shape[0] != 1:
        msg = f"from_photos takes one pair of photos, got a batch of {a.shape[0]}"
        raise InputError(msg)
    h, w = a.shape[-2:]
    scale = 1.0 if max_size is None else min(1.0, max_size / max(h, w))
    if scale < 1:
        size = (round(h * scale), round(w * scale))
        a, b = (_downscale(t, size) for t in (a, b))
    a, b = (np.clip(t[0], 0, 1) if isinstance(t, np.ndarray) else t[0].clamp(0, 1) for t in (a, b))
    if k1 is None:
        if k2 is not None:
            msg = "k2 needs k1 (the intrinsics of the first photo)"
            raise InputError(msg)
        v = _call(match, a, b).verify()
        _check_matches(v)
        return _finish(_uncalibrated(net, a, b, v, scale))
    cams = [
        _camera(k, (h, w), name).resized(tuple(a.shape[-2:]))  # ty: ignore[invalid-argument-type]
        for k, name in ((k1, "k1"), (k1 if k2 is None else k2, "k2"))
    ]
    v = _call(match, a, b).verify(*(_matrix(c, host=isinstance(a, np.ndarray)) for c in cams))
    _check_matches(v)
    rig, flipped = _rig(v, cams, baseline)
    pair, views = ((b, a), "right") if flipped else ((a, b), "left")
    result = _call(net, *pair, rig=rig, views=views)
    return _finish(PhotoStereo(result, a, v, rig=rig, flipped=flipped, scale=scale))


def _without_torch(net: StereoModel, match: MatchingModel) -> bool:
    """Whether the whole call runs on NumPy.

    No torch loaded or asked for, array runners, a sparse matcher and MLX verification (`FASTFORKS_MLX=0` turns it off).
    """
    from fastforks.matching.relative_pose import _apple_mlx  # noqa: PLC0415 - the matching package imports lazily

    return (
        arrays.torch_module() is None
        and arrays.get_outputs() == "numpy"
        and net._device is arrays.HOST  # noqa: SLF001
        and match._device is arrays.HOST  # noqa: SLF001
        and match.sparse
        and _apple_mlx()
    )


def _call(model: object, first: Any, second: Any, **options: Any) -> Any:  # noqa: ANN401 - either model, tensors or arrays
    """`model(first, second)` of two `[3, H, W]` images with results in their container (NumPy takes `HWC`)."""
    if isinstance(first, np.ndarray):
        first, second = (np.ascontiguousarray(np.moveaxis(x, 0, -1)) for x in (first, second))
        return model(first, second, outputs="numpy", **options)  # ty: ignore[call-non-callable]
    return model(first, second, outputs="torch", **options)  # ty: ignore[call-non-callable]


def _downscale(t: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if isinstance(t, np.ndarray):
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs mlx
        from fastforks.shared.mlx_resize import antialias_bilinear  # noqa: PLC0415

        out = antialias_bilinear(mx.array(np.ascontiguousarray(t)), size)  # on Metal, bit for bit torch's CPU resize
        mx.eval(out)
        return np.array(out)  # ty: ignore[invalid-return-type] - NumPy in, NumPy out
    return tf.interpolate(t, size=size, mode="bilinear", antialias=True, align_corners=False)


def _finish(photo: PhotoStereo) -> PhotoStereo:
    """`photo`, computed on tensors, as NumPy if that is the outputs setting."""
    if arrays.get_outputs() != "numpy" or not arrays.is_tensor(photo.image):
        return photo
    v = photo.matches
    maps = {f.name: arrays.to_numpy(getattr(v.geometry, f.name)) for f in dataclasses.fields(v.geometry)}
    matches = dataclasses.replace(
        v,
        points1=arrays.to_numpy(v.points1),
        points2=arrays.to_numpy(v.points2),
        scores=arrays.to_numpy(v.scores),
        inliers=arrays.to_numpy(v.inliers),
        geometry=dataclasses.replace(v.geometry, **maps),
    )
    return dataclasses.replace(
        photo,
        stereo=views_to_numpy(photo.stereo),
        matches=matches,
        **arrays.convert({k: getattr(photo, k) for k in ("image", "H1", "H2", "rectified")}, "numpy"),
    )


def _camera(k: object, size: tuple[int, int], name: str) -> Camera:
    """A `Camera` of the photo size from a `Camera` or a `[3, 3]` matrix."""
    if isinstance(k, Camera):
        if (k.height, k.width) != size:
            msg = f"{name} is a camera of {k.width}x{k.height}, the photos are {size[1]}x{size[0]}"
            raise InputError(msg)
        return k
    m = np.asarray(arrays.to_numpy(k) if arrays.is_tensor(k) else k, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all() or m[0, 0] <= 0 or m[1, 1] <= 0:
        msg = f"{name} must be a [3, 3] intrinsics matrix (fx, fy > 0) or a Camera, got shape {m.shape}"
        raise InputError(msg)
    return camera("pinhole", size[1], size[0], m[0, 0], m[1, 1], m[0, 2], m[1, 2])


def _matrix(c: Camera, *, host: bool) -> torch.Tensor:
    k = [[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]]
    if host:
        return np.array(k, np.float32)  # ty: ignore[invalid-return-type] - NumPy without torch
    return torch.tensor(k, dtype=torch.float32)


def _check_matches(v: VerifiedMatches) -> None:
    n = int(v.inliers.sum())
    if not bool(v.geometry.ok) or n < _MIN_INLIERS:
        msg = f"the photos share too little: {n} verified matches (need {_MIN_INLIERS}); take them closer together"
        raise InputError(msg)


def _rig(v: VerifiedMatches, cams: list[Camera], baseline: float) -> tuple[StereoRig, bool]:
    """The rig of the relative pose (second photo's centre on +x), and whether the photos had to be swapped."""
    rot = np.asarray(arrays.to_numpy(v.geometry.R), np.float64)  # ty: ignore[unresolved-attribute]
    t = np.asarray(arrays.to_numpy(v.geometry.t), np.float64) * baseline  # ty: ignore[unresolved-attribute]
    centre = -rot.T @ t  # the second camera's centre in the first camera's frame
    if abs(centre[0]) < max(abs(centre[1]), abs(centre[2])):
        d = centre / np.linalg.norm(centre)
        msg = (
            f"the camera moved mostly {'forward' if abs(d[2]) > abs(d[1]) else 'vertically'} between the photos"
            f" (direction x, y, z = {d[0]:.2f}, {d[1]:.2f}, {d[2]:.2f}): move it sideways; without intrinsics a"
            " vertical move works too"
        )
        raise InputError(msg)
    if centre[0] > 0:
        return StereoRig(cams[0], cams[1], rot, t), False
    return StereoRig(cams[1], cams[0], rot.T, -rot.T @ t), True


def _uncalibrated(net: StereoModel, a: torch.Tensor, b: torch.Tensor, v: VerifiedMatches, scale: float) -> PhotoStereo:
    host = isinstance(a, np.ndarray)
    sample = _sample_host if host else _sample
    keep = v.inliers
    h1, h2, size, flipped = rectify_uncalibrated(v.geometry.F, v.points1[keep], v.points2[keep], tuple(a.shape[-2:]))  # ty: ignore[invalid-argument-type, unresolved-attribute]
    if host:
        left = warp_host(a, h1, size)  # ty: ignore[invalid-argument-type]
        right, cover = warp_and_cover_host(b, h2, size)  # ty: ignore[invalid-argument-type]
    else:
        left, right = warp_homography(a, h1, size), warp_homography(b, h2, size)
        cover = warp_homography(torch.ones_like(b[:1]), h2, size)
    r = _call(net, left, right)
    if host:
        d = _visible_host(np.asarray(r.disparity, np.float32), cover)  # ty: ignore[invalid-argument-type]
    else:
        d = _visible(torch.as_tensor(r.disparity).to(a.device).float(), cover)  # ty: ignore[invalid-argument-type]
    photo = tuple(a.shape[-2:])
    disparity = sample(d, h1, photo)  # ty: ignore[invalid-argument-type]
    confidence = r.confidence
    if confidence is not None:
        confidence = confidence if host else torch.as_tensor(confidence).to(a.device)
        confidence = sample(confidence, h1, photo)  # ty: ignore[invalid-argument-type]
    device = arrays.HOST if host else disparity.device
    stereo = plain_result(disparity, confidence, {}, r.model, r.backend, r.options, device=device)  # ty: ignore[invalid-argument-type]
    return PhotoStereo(stereo, a, v, H1=h1, H2=h2, rectified=(left, right), flipped=flipped, scale=scale)  # ty: ignore[invalid-argument-type]


def _visible(d: torch.Tensor, cover: torch.Tensor) -> torch.Tensor:
    """The `[h, w]` disparity of the rectified left image, NaN where its match `x - d` is off the second photo.

    `cover`: `[1, h, w]`, the warp of ones onto the rectified second image.
    """
    h, w = d.shape
    xs = torch.arange(w, device=d.device, dtype=d.dtype) - d
    ys = torch.arange(h, device=d.device, dtype=d.dtype)[:, None].expand_as(d)
    grid = torch.stack(((xs + 0.5) / w * 2 - 1, (ys + 0.5) / h * 2 - 1), -1)[None]
    seen = tf.grid_sample(cover[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    return d.where(seen > 0.5, torch.nan)  # noqa: PLR2004 - at least half covered


def _visible_host(d: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """`_visible` on NumPy."""
    from fastforks.stereo.geometry import remap_mlx  # noqa: PLC0415 - needs mlx

    h, w = d.shape
    half, two, one = np.float32(0.5), np.float32(2), np.float32(1)
    xs = np.arange(w, dtype=np.float32) - d
    ys = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], d.shape)
    grid = np.stack(((xs + half) / np.float32(w) * two - one, (ys + half) / np.float32(h) * two - one), -1)[None]
    seen = remap_mlx.resample(cover[..., None], grid, (-np.inf, np.inf), align_corners=False)[0, ..., 0]
    return np.where(seen > half, d, np.float32(np.nan))


def _sample(rectified: torch.Tensor, homography: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Read an `[h, w]` rectified map at `homography @ x` for every pixel `x` of the `size` photo (NaN outside)."""
    grid = grid_of(homography.cpu().double(), size, tuple(rectified.shape[-2:]), rectified.device)  # ty: ignore[invalid-argument-type]
    m = rectified.float()[None, None]
    out = tf.grid_sample(m, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    inside = (grid[0].abs() <= 1).all(-1)
    return out.where(inside, torch.nan)


def _sample_host(rectified: np.ndarray, homography: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`_sample` on NumPy."""
    from fastforks.stereo.geometry import remap_mlx  # noqa: PLC0415 - needs mlx

    grid = grid_of_host(homography, size, (rectified.shape[-2], rectified.shape[-1]))
    m = np.ascontiguousarray(rectified, np.float32)[None, :, :, None]
    out = remap_mlx.resample(m, grid, (-np.inf, np.inf), align_corners=False)[0, ..., 0]
    inside = (np.abs(grid[0]) <= 1).all(-1)
    return np.where(inside, out, np.float32(np.nan))
