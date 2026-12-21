"""Metric measurement (`depth.measure`): sizes, height above the floor, area, volume and distances from 3D points."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks.depth._api import DepthResult

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as tf

    from fastforks.depth._api import DepthModel
    from fastforks.stereo.geometry.fit import OrientedBox, Plane
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["Measurement", "measure"]

DEFAULT_MODEL = "moge-2-vitb-normal"  # non-commercial weights for metric points and intrinsics
_RING = 0.15  # width of the floor ring around the object, times sqrt(object pixels)
_RING_MIN = 5  # pixels
_PLANE_TOL = 0.015  # plane inlier distance, times the ring's median distance from the camera
_PLANE_MIN = 0.3  # least inlier fraction of the ring for a support plane
_MIN_POINTS = 50


@dataclass(frozen=True)
class Measurement:
    """Result of `depth.measure`, in the unit of the points (metres for metric depth).

    Attributes:
        points: `[H, W, 3]` float32 camera-frame points that were measured (NaN where unknown).
        mask: `[H, W]` bool, the object pixels used (the mask after erosion, finite points only), or None.
        plane: The support `Plane` (floor, table) the object stands on, or None.
        box: The `OrientedBox` of the object points (standing on `plane` if there is one), or None.
        length: Longest extent of the object (along the plane if there is one), or None without a mask.
        width: The extent across `length` (along the plane), or None.
        height: Highest object point above `plane`, or None without a plane.
        area: Visible surface area of the object (sum of the pixel patches), or None.
        volume: Volume between the visible object surface and `plane` (a solid object standing on it), or None.
        distances: `[P]` float32 distances between the `between` pixel pairs (NaN at unknown points), or None.
        camera_distance: Median distance of the object points from the camera, or None.
        depth: The `DepthResult` of the model run (reuse it for further objects of the photo), or None.
    """

    points: torch.Tensor
    mask: torch.Tensor | None = None
    plane: Plane | None = None
    box: OrientedBox | None = None
    length: float | None = None
    width: float | None = None
    height: float | None = None
    area: float | None = None
    volume: float | None = None
    distances: torch.Tensor | None = None
    camera_distance: float | None = None
    depth: DepthResult | None = None

    __repr__ = short_repr


def measure(  # noqa: PLR0913 - the source, the object and the options
    source: object,
    mask: torch.Tensor | np.ndarray | None = None,
    *,
    between: torch.Tensor | np.ndarray | None = None,
    plane: Plane | Literal["auto"] | None = "auto",
    erode: int = 2,
    model: str | DepthModel = DEFAULT_MODEL,
    intrinsics: torch.Tensor | np.ndarray | None = None,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
) -> Measurement:
    """Measure an object (mask) and point-to-point distances in a photo with metric 3D points.

    ```python
    m = depth.measure("shelf.jpg", mask)  # MoGe-2 metric points; mask e.g. from segmentation (SAM)
    m.length, m.width, m.height, m.area, m.volume  # metres; m.plane: the floor it stands on
    m = depth.measure(m.depth, between=[[[120, 300], [480, 310]]])  # reuse the depth: distance of two clicks
    ```

    The object points (the mask eroded by `erode` pixels against the mixed depth at its edges) are measured
    against the support plane, fitted (RANSAC) on a ring of pixels around the mask (below its middle row: the floor
    of an upright photo): `length` and `width` along the plane, `height` above it, `volume` down to it. Monocular
    metric depth is accurate to a few percent at best and the error grows with the distance; a calibrated stereo
    result measures more precisely.

    Args:
        source: A photo (path, PIL, numpy HWC, torch CHW: `model` runs on it), a `DepthResult` with `points` or
            `depth` + `intrinsics`, a calibrated stereo result or `StereoView` (its `depth()`), a `PhotoStereo`
            with intrinsics, or a `PointCloud` of `[H, W, 3]` camera-frame points.
        mask: `[H, W]` bool of the object on the image grid; None: only `between`.
        between: `[P, 2, 2]` pixel pairs `((x1, y1), (x2, y2))` whose 3D distance is wanted.
        plane: `"auto"`: fit the support plane around the mask, None: no plane (no height, no volume), or a
            `Plane` (e.g. `stereo.geometry.fit_plane` on a floor mask).
        erode: Pixels removed from the mask edge.
        model: Depth model id or a loaded `DepthModel`, for a photo `source`; default MoGe-2 (non-commercial).
        intrinsics: `[3, 3]` intrinsics of the photo for the model (default: the model's estimate).
        mode: Backend of a model loaded from an id.
        device: Device of a model loaded from an id.

    Returns:
        The `Measurement`.

    Raises:
        InputError: Neither `mask` nor `between`, shapes that do not fit the points, too few object points, or a
            source without metric points (a relative depth, an uncalibrated stereo result).
    """
    # stereo is imported on use: `import fastforks.depth` stays without the stereo task
    from fastforks.stereo.geometry.fit import Plane, oriented_box  # noqa: PLC0415

    if mask is None and between is None:
        msg = "pass a mask (the object to measure) and/or between (pixel pairs)"
        raise InputError(msg)
    if erode < 0:
        msg = f"erode must be >= 0 pixels, got {erode}"
        raise InputError(msg)
    points, valid, result = _points_of(source, model, intrinsics, mode, device)
    h, w = valid.shape
    distances = None if between is None else _distances(points, valid, between)
    if mask is None:
        return Measurement(points, distances=distances, depth=result)
    region = _bool_map(mask, (h, w), points.device)
    obj = _erode(region, erode) & valid
    n = int(obj.sum())
    if n < _MIN_POINTS:
        msg = f"only {n} object pixels with a known point after erode={erode} (need {_MIN_POINTS}): a larger mask"
        raise InputError(msg)
    support = _support(points, valid, region, n) if plane == "auto" else plane
    if support is not None and not isinstance(support, Plane):
        msg = f"plane must be 'auto', None or a Plane, got {support!r}"
        raise InputError(msg)
    p = points[obj].cpu().double()  # float64 maths on the CPU (MPS has no float64)
    patch = _patches(points.cpu(), obj.cpu())
    if support is None:
        box = oriented_box(p)
        length, width, height, volume = float(box.size[0]), float(box.size[1]), None, None
    else:
        box = oriented_box(p, up=support.normal.cpu())
        length, width = sorted((float(box.size[0]), float(box.size[1])), reverse=True)
        above = support.distance(p.float()).cpu().double().clamp_min(0)
        height = float(above.max())
        # signed footprint: a patch facing the camera points along -patch; noise on the side walls cancels, and a
        # visible underside takes away the air below it
        volume = max(0.0, float((above * -(patch @ support.normal.cpu().double())).sum()))
    return Measurement(
        points,
        obj,
        support,
        box,
        length,
        width,
        height,
        float(patch.norm(dim=1).sum()),
        volume,
        distances,
        float(p.norm(dim=1).median()),
        result,
    )


def _points_of(
    source: object,
    model: str | DepthModel,
    intrinsics: torch.Tensor | np.ndarray | None,
    mode: str,
    device: str | torch.device | None,
) -> tuple[torch.Tensor, torch.Tensor, DepthResult | None]:
    """`(points [H, W, 3] float32, valid [H, W], DepthResult or None)` of a measurement source."""
    from fastforks.stereo.calibrated import PairViews, StereoView  # noqa: PLC0415
    from fastforks.stereo.geometry.rig import PointCloud  # noqa: PLC0415
    from fastforks.stereo.photos import PhotoStereo  # noqa: PLC0415

    if isinstance(source, PhotoStereo):
        if source.rig is None:
            msg = "an uncalibrated PhotoStereo has no metric points: pass k1 (and baseline) to from_photos"
            raise InputError(msg)
        source = source.stereo
    if isinstance(source, PairViews):
        source = source.left if source.view == "left" else source.right
    if isinstance(source, StereoView):
        return (*_stereo_points(source), None)
    if isinstance(source, PointCloud):
        pts = torch.as_tensor(source.points).float()
        if pts.dim() != 3 or pts.shape[-1] != 3:  # noqa: PLR2004
            msg = f"a PointCloud source needs [H, W, 3] points, got {tuple(pts.shape)}"
            raise InputError(msg)
        return pts, torch.as_tensor(source.valid, device=pts.device) & pts.isfinite().all(-1), None
    result = None
    if not isinstance(source, DepthResult):
        from fastforks import depth  # noqa: PLC0415 - the task module imports this one

        net = depth.load(model, mode=mode, device=device) if isinstance(model, str) else model  # ty: ignore[invalid-argument-type]
        source = result = net(source, intrinsics=intrinsics)  # ty: ignore[invalid-argument-type]
    pts = _depth_points(source)
    valid = pts.isfinite().all(-1)
    if source.mask is not None:
        valid &= source.mask.to(valid.device, torch.bool)
    return pts, valid, result


def _depth_points(r: DepthResult) -> torch.Tensor:
    if r.kind != "metric":
        warnings.warn(
            f"{r.model} gives {r.kind} depth: sizes are only relative; use a metric model (e.g. {DEFAULT_MODEL})",
            stacklevel=4,
        )
    if r.points is not None:
        pts = r.points.float()
    elif r.depth is not None and r.intrinsics is not None:
        z = r.depth.float()
        k = r.intrinsics.to(z)
        if z.dim() != 2:  # noqa: PLR2004
            msg = f"measure takes one image, got a depth map {tuple(z.shape)}"
            raise InputError(msg)
        ys, xs = torch.meshgrid(
            torch.arange(z.shape[0], device=z.device, dtype=z.dtype),
            torch.arange(z.shape[1], device=z.device, dtype=z.dtype),
            indexing="ij",
        )
        pts = torch.stack(((xs - k[0, 2]) / k[0, 0] * z, (ys - k[1, 2]) / k[1, 1] * z, z), -1)
    else:
        msg = f"{r.model} gives no 3D points (no points, no depth + intrinsics): pass intrinsics or another model"
        raise InputError(msg)
    if pts.dim() != 3:  # noqa: PLR2004
        msg = f"measure takes one image, got points {tuple(pts.shape)}"
        raise InputError(msg)
    return pts


def _stereo_points(view: object) -> tuple[torch.Tensor, torch.Tensor]:
    """Points on the original image grid of a calibrated `StereoView` (its `depth()` along the camera's rays)."""
    from fastforks.stereo.geometry.rectify import Rectification  # noqa: PLC0415

    geometry = view.rectification  # ty: ignore[unresolved-attribute]
    if not isinstance(geometry, Rectification):  # a RectifiedRig (or no rig: points() raises): one grid
        cloud = view.points(colors=False)  # ty: ignore[unresolved-attribute]
        pts = torch.as_tensor(cloud.points).float()
        return pts, torch.as_tensor(cloud.valid, device=pts.device) & pts.isfinite().all(-1)
    z = torch.as_tensor(view.depth()).float()  # ty: ignore[unresolved-attribute]
    if z.dim() != 2:  # noqa: PLR2004
        msg = f"measure takes one image, got a depth map {tuple(z.shape)}"
        raise InputError(msg)
    cam = geometry.rig.left if view.name == "left" else geometry.rig.right  # ty: ignore[unresolved-attribute]
    ys, xs = torch.meshgrid(
        torch.arange(z.shape[0], dtype=torch.float64), torch.arange(z.shape[1], dtype=torch.float64), indexing="ij"
    )
    rays, ok = cam.unproject(torch.stack((xs, ys), -1))
    pts = (rays * (z.cpu().double() / rays[..., 2])[..., None]).float().to(z.device)
    return pts, ok.to(z.device) & pts.isfinite().all(-1)


def _bool_map(mask: object, size: tuple[int, int], device: torch.device) -> torch.Tensor:
    m = torch.as_tensor(np.asarray(mask) if not isinstance(mask, torch.Tensor) else mask, device=device)
    while m.dim() > 2 and m.shape[0] == 1:  # noqa: PLR2004 - [1, H, W] masks of segmentation results
        m = m[0]
    if tuple(m.shape) != size:
        msg = f"mask must be [H, W] = {list(size)} like the points, got {list(m.shape)}"
        raise InputError(msg)
    return m.bool() if m.dtype == torch.bool or not m.is_floating_point() else m > 0.5  # noqa: PLR2004


def _grow(m: torch.Tensor, r: int) -> torch.Tensor:
    """Square dilation of a bool `[H, W]` by `r` pixels."""
    if r <= 0:
        return m
    return tf.max_pool2d(m[None, None].float(), 2 * r + 1, stride=1, padding=r)[0, 0] > 0


def _erode(m: torch.Tensor, r: int) -> torch.Tensor:
    return ~_grow(~m, r)


def _support(points: torch.Tensor, valid: torch.Tensor, region: torch.Tensor, n: int) -> Plane | None:
    """The plane the object stands on: RANSAC on a ring of pixels around its mask (None, with a warning, if none).

    Only the ring below the middle row of the object is used when it has enough points: in an upright photo the
    floor or table is there, while the wall behind the object fills the ring above.
    """
    from fastforks.stereo.geometry.fit import fit_plane  # noqa: PLC0415

    ring = _grow(region, max(_RING_MIN, round(_RING * math.sqrt(n)))) & ~region & valid
    rows = torch.arange(ring.shape[0], device=ring.device)[:, None]
    below = ring & (rows > region.nonzero()[:, 0].float().median())
    if int(below.sum()) >= _MIN_POINTS:
        ring = below
    m = int(ring.sum())
    if m >= _MIN_POINTS:
        q = points[ring]
        plane = fit_plane(q, threshold=_PLANE_TOL * float(q.norm(dim=1).median()))
        if float(plane.inliers.float().mean()) >= _PLANE_MIN:
            return plane
    warnings.warn(
        "no support plane found around the mask: no height or volume (pass plane= a fitted Plane)", stacklevel=3
    )
    return None


def _patches(points: torch.Tensor, obj: torch.Tensor) -> torch.Tensor:
    """`[N, 3]` surface patch vectors `dP/du x dP/dv` of the object pixels (their norms are the pixel areas).

    Differences to object neighbours only (no jump to the background); the mean of the two sides where both exist.
    Pixels without an object neighbour along an axis get the mean patch of the others.
    """
    p = points.cpu().double()

    def derivative(dim: int) -> tuple[torch.Tensor, torch.Tensor]:
        fwd = torch.zeros_like(p)
        ok = torch.zeros_like(obj)
        d = p.diff(dim=dim)
        both = obj.narrow(dim, 0, obj.shape[dim] - 1) & obj.narrow(dim, 1, obj.shape[dim] - 1)
        d = torch.where(both[..., None], d, 0)
        fwd.narrow(dim, 0, p.shape[dim] - 1).add_(d)
        ok.narrow(dim, 0, obj.shape[dim] - 1).logical_or_(both)
        bwd = torch.zeros_like(p)
        okb = torch.zeros_like(obj)
        bwd.narrow(dim, 1, p.shape[dim] - 1).add_(d)
        okb.narrow(dim, 1, obj.shape[dim] - 1).logical_or_(both)
        count = ok.double() + okb.double()
        return (fwd + bwd) / count.clamp_min(1)[..., None], count > 0

    du, ok_u = derivative(1)
    dv, ok_v = derivative(0)
    cross = torch.linalg.cross(du, dv)[obj]
    good = (ok_u & ok_v)[obj]
    if bool(good.any()) and not bool(good.all()):
        mean = cross[good].mean(0)
        cross = torch.where(good[:, None], cross, mean)
    return cross


def _distances(points: torch.Tensor, valid: torch.Tensor, between: object) -> torch.Tensor:
    b = torch.as_tensor(np.asarray(between, dtype=np.float64) if not isinstance(between, torch.Tensor) else between)
    if b.dim() != 3 or b.shape[1:] != (2, 2):  # noqa: PLR2004
        msg = f"between must be [P, 2, 2] pixel pairs ((x1, y1), (x2, y2)), got {list(b.shape)}"
        raise InputError(msg)
    h, w = valid.shape
    idx = b.round().long().to(points.device)
    x, y = idx[..., 0], idx[..., 1]
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clamp(0, w - 1), y.clamp(0, h - 1)
    p = points[y, x].cpu().double()
    ok = (inside & valid[y, x]).all(1).cpu()
    return (p[:, 0] - p[:, 1]).norm(dim=-1).where(ok, torch.nan).float()
