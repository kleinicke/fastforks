"""`Rectification` and `RectifiedRig` on NumPy arrays without torch: the array-only MLX stereo path.

The arithmetic of `rectify.py` / `rig.py`, element for element. Pinhole and OpenCV-distortion maps, remapped images,
depth, unrectified depth and point clouds are bit-identical to the torch CPU ones; the maps of fisheye and panorama
models differ by about 1e-4 px (`atan2` / `sin` / `cos` round differently). Maps are built in row bands on threads and
cached on the `Rectification`; the bilinear remap runs on a Metal kernel (`remap_mlx`).
"""

from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.image import _threads
from fastforks._core.lazy import lazy
from fastforks.stereo.geometry.cameras import _Base
from fastforks.stereo.geometry.rectify import _COARSE, _NHWC, _UNRECTIFY_TOL
from fastforks.stereo.geometry.rig import _check_colors, _check_size
from fastforks.stereo.geometry.xp import quiet

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from fastforks.stereo.geometry.cameras import Camera
    from fastforks.stereo.geometry.rectify import Rectification
    from fastforks.stereo.geometry.rig import RectifiedRig
else:
    torch = lazy("torch")

__all__ = [
    "depth",
    "image_nhwc",
    "in_bands",
    "maps_valid",
    "point_cloud",
    "prepare",
    "remap",
    "rig_depth",
    "rig_points",
    "torch_free",
    "unrectify",
]

_BAND = 64  # rows per thread job


def torch_free(*values: object) -> bool:
    """Whether the public geometry methods compute `values` here: NumPy arrays in an MLX process without torch."""
    return (
        arrays.torch_module() is None and "mlx.core" in sys.modules and all(isinstance(v, np.ndarray) for v in values)
    )


def in_bands(rows: int, work: Callable[[int, int], None]) -> None:
    """`work(first, past_last)` over bands of `rows` rows, on the image threads (NumPy releases the GIL)."""

    def band(v0: int) -> None:
        with quiet():  # per thread
            work(v0, min(v0 + _BAND, rows))

    starts = range(0, rows, _BAND)
    if len(starts) == 1:
        band(0)
        return
    try:
        rest = [_threads().submit(band, v0) for v0 in starts[1:]]
    except RuntimeError:  # interpreter shutdown: computed on this thread
        for v0 in starts:
            band(v0)
        return
    band(0)
    for f in rest:
        f.result()


def _project(cam: Camera, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[Any, np.ndarray]:
    if isinstance(cam, _Base):
        return cam._project_normalized(x, y, z)  # noqa: SLF001  # ty: ignore[invalid-argument-type, invalid-return-type]
    # a camera class of the caller's: written for tensors
    (mx_, my), ok = cam._project_normalized(*(torch.from_numpy(np.ascontiguousarray(a)) for a in (x, y, z)))  # noqa: SLF001
    return (mx_.numpy(), my.numpy()), ok.numpy()


# ----- rectification maps -----


def _build_grid(rect: Rectification) -> tuple[np.ndarray, np.ndarray]:
    """`Rectification._build(grid=True)`: `grid_sample` coordinates `[2, H, W, 2]` (-2 invalid), valid `[2, H, W]`."""
    nh, nw = rect.size
    out = np.empty((2, nh, nw, 2), np.float32)
    valid = np.empty((2, nh, nw), bool)
    f, cx, cy = rect.f, float(rect.P1[0, 2]), float(rect.P1[1, 2])
    cols = ((np.arange(nw) - cx) / f).astype(np.float32)

    def side(cam: Camera, rot: np.ndarray, grid: np.ndarray, ok_out: np.ndarray) -> None:
        h, w = cam.size

        def work(v0: int, v1: int) -> None:
            row = ((np.arange(v0, v1) - cy) / f).astype(np.float32)[:, None]
            x, y, z = (cols * float(rot[0, k]) + (row * float(rot[1, k]) + float(rot[2, k])) for k in range(3))
            (mx_, my), ok = _project(cam, x, y, z)
            sx, sy = grid[v0:v1, :, 0], grid[v0:v1, :, 1]
            sx[...] = mx_
            sx *= cam.fx
            sx += cam.cx
            sy[...] = my
            sy *= cam.fy
            sy += cam.cy
            ok = ok & (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)  # also drops NaN
            sx *= 2 / (w - 1)
            sx -= 1
            sy *= 2 / (h - 1)
            sy -= 1
            grid[v0:v1][~ok] = -2.0
            ok_out[v0:v1] = ok

        in_bands(nh, work)

    for i, (cam, rot) in enumerate(zip((rect.rig.left, rect.rig.right), (rect.R1, rect.R2), strict=True)):
        side(cam, rot, out[i], valid[i])
    out.flags.writeable = valid.flags.writeable = False
    return out, valid


def _grid(rect: Rectification) -> tuple[np.ndarray, np.ndarray]:
    key = ("grid", "host")
    with rect._lock:  # noqa: SLF001 - the host's entries of its map cache
        if key not in rect._cache:  # noqa: SLF001
            rect._cache[key] = _build_grid(rect)  # noqa: SLF001
        return rect._cache[key]  # noqa: SLF001


def prepare(rect: Rectification) -> None:
    """`Rectification.prepare` here: the maps of `remap`, `depth` and `unrectify` of the left view."""
    _grid(rect)
    _unrectify_map(rect, 0)


def maps_valid(rect: Rectification) -> np.ndarray:
    """`[2, H, W]` mask of the rectified pixels with a source pixel (read-only)."""
    return _grid(rect)[1]


# ----- remap -----


def image_nhwc(img: np.ndarray, what: str) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """`[N, H, W, C]` view of a NumPy image and a function that restores its layout at the output's size."""
    if not isinstance(img, np.ndarray):
        msg = f"{what} must be a numpy array or torch tensor, got {type(img).__name__}"
        raise InputError(msg)
    if img.dtype.kind not in "uif":
        msg = f"{what} has unsupported dtype {img.dtype}"
        raise InputError(msg)
    shape = img.shape
    if img.ndim not in _NHWC:
        msg = f"{what} must be [H, W], [H, W, C] or [B, H, W, C], got shape {shape}"
        raise InputError(msg)
    lead, tail = _NHWC[img.ndim]
    x = img.reshape(*(1 for _ in lead), *shape, *(1 for _ in tail))

    def restore(out: np.ndarray) -> np.ndarray:
        head = 1 if len(shape) == 4 else 0  # noqa: PLR2004 - [B, H, W, C]
        return out.reshape(*shape[:head], *out.shape[1:3], *shape[head + 2 :])

    return x, restore


def _bilinear(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """`remap_mlx.resample` in NumPy, in `x`'s float type (float64 images: Metal has no float64)."""
    n, height, width, channels = x.shape
    _, h, w, _ = grid.shape
    out = np.empty((n, h, w, channels), x.dtype)
    t = x.dtype.type
    for i in range(n):
        g = grid[i // (n // 2)]
        flat = x[i].reshape(-1, channels)

        def work(v0: int, v1: int, i: int = i, g: np.ndarray = g, flat: np.ndarray = flat) -> None:
            ix = (g[v0:v1, :, 0].astype(x.dtype) + t(1)) * t((width - 1) / 2)
            iy = (g[v0:v1, :, 1].astype(x.dtype) + t(1)) * t((height - 1) / 2)
            x0, y0 = np.floor(ix), np.floor(iy)
            dx, dy = ix - x0, iy - y0
            ex, ey = t(1) - dx, t(1) - dy
            xi, yi = x0.astype(np.int64), y0.astype(np.int64)
            acc = None
            for ox, oy, weight in ((0, 0, ey * ex), (1, 0, ey * dx), (0, 1, dy * ex), (1, 1, dy * dx)):
                a, b = xi + ox, yi + oy
                inside = (a >= 0) & (a < width) & (b >= 0) & (b < height)
                term = flat[np.where(inside, b * width + a, 0)] * (weight * inside)[..., None]
                acc = term if acc is None else acc + term
            out[i, v0:v1] = acc

        in_bands(h, work)
    return out


def _sample_pair(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """`[N, H, W, C]` (the left images, then the right ones) rectified; the input dtype, integers rounded."""
    from fastforks.stereo.geometry import remap_mlx  # noqa: PLC0415 - MLX only where it runs

    dtype = x.dtype
    if dtype.kind == "u" and dtype.itemsize <= 2:  # noqa: PLR2004 - uint8, uint16: the kernel reads and writes them
        return remap_mlx.resample(x, grid, (0.0, float(np.iinfo(dtype).max)))
    wide = np.float64 if dtype == np.float64 else np.float32
    y = np.ascontiguousarray(x, dtype=wide)
    # `keep_range`: float rounding must not push values out of the source's range (a NaN source gives NaN limits)
    low, high = np.minimum(y.min(), 0), np.maximum(y.max(), 0)  # ty: ignore[invalid-argument-type]
    if wide is np.float32 and not np.isnan(low + high):
        out = remap_mlx.resample(y, grid, (float(low), float(high)))
    else:
        out = np.minimum(np.maximum(_bilinear(y, grid), low), high)
    if dtype.kind in "ui":
        info = np.iinfo(dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(dtype, copy=False)


def remap(
    rect: Rectification, left: np.ndarray, right: np.ndarray, *, return_valid: bool = False
) -> tuple[np.ndarray, ...]:
    """`rect.remap` for NumPy images `[H, W]`, `[H, W, C]` or `[B, H, W, C]`."""
    x_left, restore_left = image_nhwc(left, "left")
    x_right, restore_right = image_nhwc(right, "right")
    for name, x, cam in (("left", x_left, rect.rig.left), ("right", x_right, rect.rig.right)):
        if x.shape[1:3] != cam.size:
            msg = (
                f"{name} image is {x.shape[1]}x{x.shape[2]} (height x width) but the camera is"
                f" {cam.size[0]}x{cam.size[1]}"
            )
            raise InputError(msg)
    if x_left.shape != x_right.shape:
        nchw = [(x.shape[0], x.shape[3], *x.shape[1:3]) for x in (x_left, x_right)]
        msg = f"left and right images differ: {nchw[0]} vs {nchw[1]}"
        raise InputError(msg)
    grid, valid = _grid(rect)
    n = x_left.shape[0]
    out = _sample_pair(np.concatenate([x_left, x_right]), grid)
    result = (restore_left(out[:n]), restore_right(out[n:]))
    if return_valid:
        result += (valid[0].copy(), valid[1].copy())
    return result


# ----- depth and point clouds -----


def _at_least_float32(d: np.ndarray) -> np.ndarray:
    return d if d.dtype.kind == "f" and d.dtype.itemsize >= 4 else d.astype(np.float32)  # noqa: PLR2004


def rig_depth(rig: RectifiedRig, disparity: np.ndarray, *, euclidean: bool, view: str) -> np.ndarray:
    """`RectifiedRig.depth` of a NumPy disparity."""
    _check_size(disparity, rig.size, "disparity")  # ty: ignore[invalid-argument-type]
    d = _at_least_float32(disparity)
    with quiet():
        denom = d + rig.doffs
        ok = np.isfinite(denom) & (denom > 0)
        z = np.where(ok, (1 / np.where(ok, denom, 1)) * (rig.f * rig.baseline), math.nan)  # torch's order
        if euclidean:
            h, w = d.shape[-2:]
            x = (np.arange(w, dtype=z.dtype) - rig._cx_of(view)) / rig.f  # noqa: SLF001  # ty: ignore[invalid-argument-type]
            y = ((np.arange(h, dtype=z.dtype) - rig.cy) / rig.f)[:, None]
            z = z * np.sqrt(1 + x * x + y * y)
    return np.asarray(z)


def rig_points(rig: RectifiedRig, disparity: np.ndarray, view: str = "left") -> tuple[np.ndarray, np.ndarray]:
    """`RectifiedRig._points` of a NumPy disparity: `(points [..., H, W, 3], valid [..., H, W])`."""
    _check_size(disparity, rig.size, "disparity")  # ty: ignore[invalid-argument-type]
    d = _at_least_float32(disparity)
    h, w = d.shape[-2:]
    with quiet():
        denom = d + rig.doffs
        valid = np.isfinite(denom) & (denom > 0)
        z = np.where(valid, (1 / np.where(valid, denom, 1)) * (rig.f * rig.baseline), math.nan)  # torch's order
        u = np.arange(w, dtype=d.dtype)
        v = np.arange(h, dtype=d.dtype)[:, None]
        cx, cy = rig._cx_of(view), rig.cy  # noqa: SLF001  # ty: ignore[invalid-argument-type]
        points = np.stack(
            np.broadcast_arrays((u - cx) * z / rig.f, (v - cy) * z / rig.f, z),
            -1,
        )
    return points, valid


def depth(rect: Rectification, disparity: np.ndarray, *, euclidean: bool, side: int) -> np.ndarray:
    """`rect.depth` of a NumPy disparity: NaN also where the rectified pixel has no source pixel."""
    z = rig_depth(rect.rectified, disparity, euclidean=euclidean, view="left")
    z[..., ~maps_valid(rect)[side]] = math.nan
    return z


def point_cloud(
    rect: Rectification, disparity: np.ndarray, *, colors: np.ndarray | None, frame: str, side: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """The fields of `rect.point_cloud` of a NumPy disparity."""
    points, valid = rig_points(rect.rectified, disparity)
    valid = valid & maps_valid(rect)[side]
    points[~valid] = math.nan
    if frame == "camera":
        rot = np.asarray((rect.R1, rect.R2)[side], points.dtype)
        points = (points.reshape(-1, 3) @ rot).reshape(points.shape)  # one 2-D product, as torch's matmul rounds
    return points, valid, _check_colors(colors, valid)  # ty: ignore[invalid-return-type]


# ----- back into the original image -----


def _to_rectified(rect: Rectification, pix: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`Rectification._to_rectified`: rectified pixel, `z_src / z_rect` and validity of original float64 pixels."""
    ray, ok = (rect.rig.left, rect.rig.right)[side].unproject(pix)
    k = rect.P1[:, :3] @ (rect.R1, rect.R2)[side]
    with quiet():
        x, y, z_rect = (ray[..., 0] * k[i, 0] + ray[..., 1] * k[i, 1] + ray[..., 2] * k[i, 2] for i in range(3))
        ok = ok & (z_rect > 0)
        z_safe = np.where(ok, z_rect, 1.0)
        return np.stack([x, y], -1) / z_safe[..., None], np.where(ok, ray[..., 2] / z_safe, 0.0), ok


def _unrectify_rows(  # noqa: PLR0913, PLR0917
    rect: Rectification, coarse: np.ndarray, v0: int, v1: int, grid: np.ndarray, factor: np.ndarray, side: int
) -> None:
    """`Rectification._unrectify_rows` (see there) in NumPy float32."""
    cam = (rect.rig.left, rect.rig.right)[side]
    (_, w), (nh, nw) = cam.size, rect.size
    u = np.arange(w, dtype=np.float32)
    v = np.arange(v0, v1, dtype=np.float32)[:, None]
    ju, jv = np.floor_divide(u, _COARSE).astype(np.int64), np.floor_divide(v, _COARSE).astype(np.int64)
    a = (u / _COARSE - ju.astype(np.float32))[..., None]
    b = (v / _COARSE - jv.astype(np.float32))[..., None]
    q00, q01, q10, q11 = coarse[jv, ju], coarse[jv, ju + 1], coarse[jv + 1, ju], coarse[jv + 1, ju + 1]
    q = (1 - b) * ((1 - a) * q00 + a * q01) + b * ((1 - a) * q10 + a * q11)
    du = ((1 - b) * (q01 - q00) + b * (q11 - q10)) / _COARSE
    dv = ((1 - a) * (q10 - q00) + a * (q11 - q01)) / _COARSE
    f, cx, cy = rect.f, float(rect.P1[0, 2]), float(rect.P1[1, 2])
    rot = (rect.R1, rect.R2)[side]
    r = [[float(rot[i, k]) for k in range(3)] for i in range(3)]

    def project(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x, y = (q[..., 0] - cx) / f, (q[..., 1] - cy) / f
        sx, sy, sz = (x * r[0][k] + (y * r[1][k] + r[2][k]) for k in range(3))
        (mx_, my), ok = _project(cam, sx, sy, sz)
        return mx_ * cam.fx + cam.cx - u, my * cam.fy + cam.cy - v, ok, sz

    for _ in range(2):
        ex, ey, _, _ = project(q)
        q = q - du * ex[..., None] - dv * ey[..., None]
    ex, ey, ok, fac = project(q)
    slow = ~(np.hypot(ex, ey) <= _UNRECTIFY_TOL) | ~ok  # also NaN: a cell with an invalid corner
    iy, ix = np.nonzero(slow)
    if len(iy):  # float64 for these pixels (borders of the valid region)
        pix = np.stack([ix.astype(np.float64), (iy + v0).astype(np.float64)], -1)
        uv64, fac64, ok64 = _to_rectified(rect, pix, side)
        q[iy, ix] = uv64.astype(np.float32)
        fac = np.array(fac)
        fac[iy, ix] = fac64.astype(np.float32)
        ok = np.array(ok)
        ok[iy, ix] = ok64
    ok = ok & (q[..., 0] >= 0) & (q[..., 0] <= nw - 1) & (q[..., 1] >= 0) & (q[..., 1] <= nh - 1)
    scale = np.array([2 / (nw - 1), 2 / (nh - 1)], np.float32)
    grid[...] = np.where(ok[..., None], q * scale - 1, np.float32(-2.0))
    factor[...] = np.where(ok, fac, np.float32(math.nan))


def _build_unrectify(rect: Rectification, side: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = (rect.rig.left, rect.rig.right)[side].size
    u = np.arange(0, w - 1 + 2 * _COARSE, _COARSE, dtype=np.float64)
    v = np.arange(0, h - 1 + 2 * _COARSE, _COARSE, dtype=np.float64)
    uv, _, ok = _to_rectified(rect, np.stack(np.broadcast_arrays(u, v[:, None]), -1), side)
    coarse = np.where(ok[..., None], uv, math.nan).astype(np.float32)
    grid = np.empty((h, w, 2), np.float32)
    factor = np.empty((h, w), np.float32)
    in_bands(h, lambda v0, v1: _unrectify_rows(rect, coarse, v0, v1, grid[v0:v1], factor[v0:v1], side))
    return grid, factor


def _unrectify_map(rect: Rectification, side: int) -> tuple[np.ndarray, np.ndarray]:
    key = ("unrectify" if side == 0 else "unrectify-right", "host")
    with rect._lock:  # noqa: SLF001
        if key not in rect._cache:  # noqa: SLF001
            rect._cache[key] = _build_unrectify(rect, side)  # noqa: SLF001
        return rect._cache[key]  # noqa: SLF001


def unrectify(rect: Rectification, d: np.ndarray, *, euclidean: bool, side: int) -> np.ndarray:
    """`rect.unrectify` of a NumPy depth map (nearest neighbour)."""
    _check_size(d, rect.size, "depth")  # ty: ignore[invalid-argument-type]
    grid, factor = _unrectify_map(rect, side)
    nh, nw = rect.size
    x = d.astype(np.float32).reshape(-1, nh, nw)
    with quiet():
        x = np.where(maps_valid(rect)[side] & (x > 0), x, np.float32(math.nan)).reshape(len(x), -1)
    if euclidean:
        factor = np.where(np.isnan(factor), np.float32(math.nan), np.float32(1.0))
    h, w = factor.shape
    out = np.empty((len(x), h, w), np.float32)

    def work(v0: int, v1: int) -> None:
        # nearest sampling copies NaN holes; pixels outside the grid read 0 and the NaN factor turns them into holes
        ix = np.rint((grid[v0:v1, :, 0] + np.float32(1)) * np.float32((nw - 1) / 2))
        iy = np.rint((grid[v0:v1, :, 1] + np.float32(1)) * np.float32((nh - 1) / 2))
        inside = (ix >= 0) & (ix < nw) & (iy >= 0) & (iy < nh)
        index = np.where(inside, iy.astype(np.int64) * nw + ix.astype(np.int64), 0)
        out[:, v0:v1] = np.where(inside, x[:, index], np.float32(0)) * factor[v0:v1]

    in_bands(h, work)
    return out.reshape(*d.shape[:-2], h, w)
