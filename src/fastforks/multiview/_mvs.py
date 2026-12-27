"""`multiview.mvs_views`: a COLMAP model and its photos -> the inputs of calibrated MVS, one set per photo."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.outputs import short_repr

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence
    from pathlib import Path

    from fastforks.matching.colmap import ColmapModel
    from fastforks.stereo.geometry.cameras import Camera

__all__ = ["MVSView", "mvs_views"]

_log = logging.getLogger("fastforks")
_BEST_ANGLE = 5.0  # degrees between the two viewing rays of a point (MVSNet's and PatchmatchNet's colmap_input.py)
_SPREAD = (1.0, 10.0)  # degrees: how fast a smaller / a larger angle loses weight (same source)
_QUANTILES = (0.01, 0.99)  # of the depths of the reference's points; the range is widened by `_MARGIN` (same source)
_MARGIN = (0.75, 1.25)


@dataclass(frozen=True)
class MVSView:
    """One reference photo with its source views: `model(view.images, **view.cameras)` predicts its depth.

    Attributes:
        names: Image names in the COLMAP model, the reference first, then the sources, best first.
        images: Their pixels, `[H, W, 3]` uint8 each, without lens distortion (as `intrinsics` describe them).
        intrinsics: `[N, 3, 3]` float64 OpenCV pixel matrices.
        cam_to_world: `[N, 4, 4]` float64 camera-to-world matrices in the frame and unit of the COLMAP model.
        depth_range: `(near, far)` of the reference, from the 3D points it observes.
        mask: `[H, W]` bool: the pixels of the reference that its photo covers (false in the border that removing
            the distortion or a common size for photos of several sizes leaves black).
        shared: 3D points each source shares with the reference.
    """

    names: tuple[str, ...]
    images: list[np.ndarray]
    intrinsics: np.ndarray
    cam_to_world: np.ndarray
    depth_range: tuple[float, float]
    mask: np.ndarray
    shared: tuple[int, ...]

    __repr__ = short_repr

    @property
    def cameras(self) -> dict[str, Any]:
        """The keyword arguments of the model call: `intrinsics`, `cam_to_world` and `depth_range`."""
        return {"intrinsics": self.intrinsics, "cam_to_world": self.cam_to_world, "depth_range": self.depth_range}


def mvs_views(
    model: str | os.PathLike[str] | ColmapModel,
    images: str | os.PathLike[str] | None = None,
    *,
    sources: int = 8,
    long_side: int = 1024,
) -> list[MVSView]:
    """Choose the source views and the depth range of every photo of a COLMAP model, for calibrated MVS.

    ```python
    views = multiview.mvs_views("scene/out", "scene/images")  # out: of `fastforks sfm ... --reconstruct`
    mvs = multiview.load("patchmatchnet")  # or mvsanywhere
    results = [mvs(v.images, **v.cameras) for v in views]
    ```

    A source is good when it shares many 3D points with the reference and sees them under a useful angle: each shared
    point counts most at 5 degrees between the two viewing rays, and less the further the angle is from that. The depth
    range spans the reference's 3D points (1 % to 99 %), widened by a quarter on both sides. Both rules are those of
    the scripts that MVSNet and PatchmatchNet ship for COLMAP models.

    The photos are read once, scaled down to `long_side` and resampled without lens distortion. Photos of several sizes
    get one common size: the largest height and width, with each photo at the top left and `mask` false outside it.

    Args:
        model: The COLMAP model folder (or a folder with `sparse/0`), from `matching.sfm.reconstruct`, COLMAP or a
            dataset, or a `matching.ColmapModel`. Its images must list the 3D points they observe.
        images: The folder the model's image names are relative to; default `images/` next to the model folder or up to
            three folders above it. Downscaled copies of the photos work.
        sources: Source views per photo (fewer where fewer overlap). More are slower and rarely better.
        long_side: Longest side in pixels of the images returned (never scaled up).

    Returns:
        One `MVSView` per photo that has a source, in the order of the image names. The others are left out with a
        warning.

    Raises:
        InputError: No model there, no photos found, a photo that does not match its camera, no photo with a source
            (a model without observations, say), or `sources` / `long_side` out of range.
    """
    from fastforks.matching.colmap import ColmapModel, read_colmap_model  # noqa: PLC0415 - imports the matching task

    for name, value, least in (("sources", sources, 1), ("long_side", long_side, 64)):
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            msg = f"{name} must be an int >= {least}, got {value!r}"
            raise InputError(msg)
    if not isinstance(model, ColmapModel):
        model = read_colmap_model(model)  # ty: ignore[invalid-argument-type]
    from fastforks.matching.localize import _image_folder  # noqa: PLC0415 - as above

    folder = _image_folder(model, images)
    ims = sorted(model.images.values(), key=lambda im: im.name)
    picks = _pick([im.point3d_ids for im in ims], np.stack([im.world_to_cam for im in ims]), model, sources)
    if lost := [im.name for im, pick in zip(ims, picks, strict=True) if pick is None]:
        if len(lost) == len(ims):
            msg = f"{model.path}: no two images observe the same 3D points (a model written without tracks?)"
            raise InputError(msg)
        _log.warning("mvs_views: %d photos share no 3D points with another one, left out: %s", len(lost), lost[:5])
    used = sorted({i for r, pick in enumerate(picks) if pick is not None for i in (r, *pick[0])})
    photos = {i: _photo(folder / ims[i].name, model.cameras[ims[i].camera_id], long_side) for i in used}
    h, w = (max(p[0].shape[a] for p in photos.values()) for a in (0, 1))
    photos = {i: (_pad(im, h, w), k, _pad(mask, h, w)) for i, (im, k, mask) in photos.items()}
    out = []
    for r, pick in enumerate(picks):
        if pick is None:
            continue
        order = (r, *pick[0])
        out.append(
            MVSView(
                names=tuple(ims[i].name for i in order),
                images=[photos[i][0] for i in order],
                intrinsics=np.stack([photos[i][1] for i in order]),
                cam_to_world=np.stack([np.linalg.inv(ims[i].world_to_cam) for i in order]),
                depth_range=pick[2],
                mask=photos[r][2],
                shared=pick[1],
            )
        )
    return out


def _pick(
    observed: Sequence[np.ndarray], world_to_cam: np.ndarray, model: ColmapModel, sources: int
) -> list[tuple[list[int], tuple[int, ...], tuple[float, float]] | None]:
    """Per image the best sources, the points shared with each and the depth range; `None`: no source."""
    n = len(observed)
    rows = [np.flatnonzero(np.isin(model.point_ids, ids)) for ids in observed]  # each point once per image
    image = np.repeat(np.arange(n), [len(r) for r in rows])
    point = np.concatenate(rows)
    order = np.argsort(point, kind="stable")
    image = image[order]  # observations grouped by point: those of point p are image[start[p]:start[p + 1]]
    start = np.concatenate([[0], np.cumsum(np.bincount(point, minlength=len(model.points)))])
    r, t = world_to_cam[:, :3, :3], world_to_cam[:, :3, 3]
    centres = -np.einsum("nji,nj->ni", r, t)
    out: list[tuple[list[int], tuple[int, ...], tuple[float, float]] | None] = []
    for i, mine in enumerate(rows):
        z = model.points[mine] @ r[i, 2] + t[i, 2]
        mine, z = mine[z > 0], z[z > 0]  # noqa: PLW2901 - points in front of the camera
        count = start[mine + 1] - start[mine]  # images that observe each of them
        other = image[np.repeat(start[mine] - (np.cumsum(count) - count), count) + np.arange(count.sum())]
        xyz = np.repeat(model.points[mine], count, axis=0)
        a, b = centres[i] - xyz, centres[other] - xyz
        cos = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-300)
        off = np.degrees(np.arccos(np.clip(cos, -1, 1))) - _BEST_ANGLE
        weight = np.exp(-0.5 * (off / np.where(off <= 0, *_SPREAD)) ** 2)
        score = np.bincount(other, weight, minlength=n)
        shared = np.bincount(other, minlength=n)
        score[i] = 0
        best = [int(j) for j in np.argsort(-score, kind="stable")[:sources] if score[j] > 0]
        if not best:
            out.append(None)
            continue
        near, far = (float(np.quantile(z, q)) * m for q, m in zip(_QUANTILES, _MARGIN, strict=True))
        out.append((best, tuple(int(shared[j]) for j in best), (near, far)))
    return out


def _photo(path: Path, camera: Camera, long_side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The photo at most `long_side` long and without distortion `[H, W, 3]` uint8, its `K`, the pixels it covers."""
    from PIL import Image, UnidentifiedImageError  # noqa: PLC0415 - only for reading images

    from fastforks.stereo.geometry.cameras import Pinhole  # noqa: PLC0415 - imports the stereo task

    try:
        with Image.open(path) as f:  # the stored pixels, not turned by EXIF: COLMAP's cameras describe those
            fw, fh = f.size
            if abs(camera.width * fh / (camera.height * fw) - 1) > 0.02:  # noqa: PLR2004 - rounding of small copies
                msg = f"{path}: {fw}x{fh} px is not the camera's {camera.width}x{camera.height} px nor a copy of it"
                raise InputError(msg)
            s = min(1.0, long_side / max(fw, fh))
            size = (max(1, round(fh * s)), max(1, round(fw * s)))
            rgb = f.convert("RGB")
    except (OSError, UnidentifiedImageError) as e:
        msg = f"{path}: cannot read the photo: {e}"
        raise InputError(msg) from None
    if s < 1:
        rgb = rgb.resize(size[::-1], Image.Resampling.LANCZOS)
    pixels = np.asarray(rgb)
    cam = camera.resized(size)
    k = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]])
    if isinstance(cam, Pinhole):
        return pixels, k, np.ones(size, dtype=bool)
    pixels, mask = _undistort(pixels, cam, k)
    return pixels, k, mask


def _undistort(pixels: np.ndarray, camera: Camera, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`pixels` `[H, W, 3]` of `camera` as the pinhole camera `k` of the same size sees them, and where it can."""
    h, w, _ = pixels.shape
    x, y = (np.arange(w) - k[0, 2]) / k[0, 0], (np.arange(h) - k[1, 2]) / k[1, 1]
    rays = np.stack([np.broadcast_to(x, (h, w)), np.broadcast_to(y[:, None], (h, w)), np.ones((h, w))], -1)
    uv, valid = camera.project(rays)
    u, v = uv[..., 0], uv[..., 1]
    edge = 0.01  # px: a camera with coefficients of zero keeps its border
    with np.errstate(invalid="ignore"):
        mask = valid & (u >= -edge) & (v >= -edge) & (u <= w - 1 + edge) & (v <= h - 1 + edge)
    u, v = (np.clip(np.where(mask, c, 0), 0, n - 1) for c, n in ((u, w), (v, h)))
    x0, y0 = np.minimum(u.astype(np.int64), max(w - 2, 0)), np.minimum(v.astype(np.int64), max(h - 2, 0))
    fx, fy = ((c - c0).astype(np.float32)[..., None] for c, c0 in ((u, x0), (v, y0)))
    top = pixels[y0, x0] * (1 - fx) + pixels[y0, x0 + 1] * fx
    low = pixels[y0 + 1, x0] * (1 - fx) + pixels[y0 + 1, x0 + 1] * fx
    out = np.rint(top * (1 - fy) + low * fy).astype(np.uint8)
    out[~mask] = 0
    return out, mask


def _pad(x: np.ndarray, h: int, w: int) -> np.ndarray:
    """`x` `[H, W, ...]` at the top left of an `h x w` canvas of zeros."""
    if x.shape[:2] == (h, w):
        return x
    out = np.zeros((h, w, *x.shape[2:]), x.dtype)
    out[: x.shape[0], : x.shape[1]] = x
    return out
