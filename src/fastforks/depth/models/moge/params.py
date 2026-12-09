"""MoGe's options, sizes and host-side geometry: torch-free (the MLX runner imports them).

The token grid of an image, the view-plane axes, the focal length / z shift fit (`recover_focal_shift`), the camera
check and the post-processing of the maps are NumPy; `model.py` (torch) imports them back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import InputError

if TYPE_CHECKING:
    from collections.abc import Sequence

_TOKENS = (1200, 3600)  # num_tokens_range of the released checkpoints
REFINE_STEPS = 3  # MoGe-3 infer default
DEPTH_RES = 256  # MoGe-3 refiner_depth_resolution: z bins per unit of log depth
FIT = (64, 64)  # recover_focal_shift subsample
_BAND = 1 << 17  # output pixels of one band of `finish`: its temporaries stay in the CPU cache

# MoGe accepts relative |fy - fx| / fx (and skew) and |c - size / 2| / size up to these (NYU: cy is 2.9 % off)
_FY_TOL, _CENTRE_TOL = 0.01, 0.05


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    arch: str  # "vits", "vitb" or "vitl"
    version: int  # 2 or 3 (sparse refiner)
    resolution_level: int  # 0-9: 1200-3600 ViT tokens
    normals: bool  # also run the normal head


def grid(h: int, w: int, resolution_level: int) -> tuple[int, int]:
    """Token rows and columns for an `h x w` image (upstream `MoGeModel.forward`)."""
    n = int(_TOKENS[0] + resolution_level / 9 * (_TOKENS[1] - _TOKENS[0]))
    a = w / h
    return round((n / a) ** 0.5), round((n * a) ** 0.5)


def _linspace(a: float, b: float, n: int) -> np.ndarray:
    """`torch.linspace` on the CPU: float32 steps from both ends (symmetric)."""
    start, end = np.float32(a), np.float32(b)
    if n == 1:
        return np.asarray([start], np.float32)
    step = (end - start) / np.float32(n - 1)
    i = np.arange(n, dtype=np.float32)
    return np.where(i < n // 2, start + step * i, end - step * (np.float32(n - 1) - i)).astype(np.float32)


def plane_axes(w: int, h: int, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """The `u` (`[w]`) and `v` (`[h]`) axes of upstream `normalized_view_plane_uv`: pixel centres, half diagonal 1."""
    sx, sy = aspect / (1 + aspect**2) ** 0.5, 1 / (1 + aspect**2) ** 0.5
    return _linspace(-sx * (w - 1) / w, sx * (w - 1) / w, w), _linspace(-sy * (h - 1) / h, sy * (h - 1) / h, h)


def nearest_index(n: int, m: int) -> np.ndarray:
    """The source indices `F.interpolate(mode="nearest")` reads for `m` of `n` samples (float32 scale, like torch)."""
    scale = np.float32(n) / np.float32(m)
    return np.minimum(np.floor(np.arange(m, dtype=np.float32) * scale).astype(np.int64), n - 1)


def solve_shift_item(uv: np.ndarray, xyz: np.ndarray, focal: float | None) -> float:
    """Levenberg-Marquardt for `min_s |f * xy / (z + s) - uv|^2` over valid points (`uv` `[n, 2]`, `xyz` `[n, 3]`).

    `f` is the given focal length or, if `None`, the optimal one for each `s` (upstream `solve_optimal_focal_shift`).
    float64; the sums are BLAS dot products over the n valid points and the scalars Python floats (an iteration is
    about 15 vector operations; moge-2-vitb 1482 x 994 on Windows: 10.5 -> about 1 ms).
    """
    u, v, x, y, z = (np.ascontiguousarray(c) for c in (uv[:, 0], uv[:, 1], xyz[:, 0], xyz[:, 1], xyz[:, 2]))
    dot = np.dot

    def residual(s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q = 1 / (z + s)
        px, py = x * q, y * q
        qx, qy = px * q, py * q  # -dp/ds
        if focal is None:
            a, b = dot(px, u) + dot(py, v), dot(px, px) + dot(py, py)
            da, db = -(dot(qx, u) + dot(qy, v)), -2 * (dot(px, qx) + dot(py, qy))
            f, df = a / b, (da * b - a * db) / (b * b)
        else:
            f, df = focal, 0.0
        return f * px - u, f * py - v, df * px - f * qx, df * py - f * qy

    s, lam = 0.0, 1e-3
    rx, ry, jx, jy = residual(s)
    cost = dot(rx, rx) + dot(ry, ry)
    for _ in range(100):
        g, hess = dot(jx, rx) + dot(jy, ry), dot(jx, jx) + dot(jy, jy)
        step = -g / max(hess * (1 + lam), 1e-300)
        r2 = residual(s + step)
        c2 = dot(r2[0], r2[0]) + dot(r2[1], r2[1])
        if math.isfinite(c2) and c2 <= cost:
            s, (rx, ry, jx, jy), cost, lam = s + step, r2, c2, lam / 10
        else:
            lam *= 10
        if abs(step) <= 1e-13 * (abs(s) + 1e-9):
            break
    return s


def focal_shift(points: np.ndarray, mask: np.ndarray, focal: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Upstream `recover_focal_shift` of affine points `[B, H, W, 3]` (float32) and mask `[B, H, W]` (bool).

    Returns (focal relative to the half diagonal, z shift), `[B]` float32.
    """
    h, w = points.shape[1:3]
    ri, ci = nearest_index(h, FIT[0]), nearest_index(w, FIT[1])
    return _fit(points[:, ri][:, :, ci], mask[:, ri][:, :, ci], (h, w), focal)


def _fit(
    points: np.ndarray, mask: np.ndarray, size: tuple[int, int], focal: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """`focal_shift` of the points and mask already at the `FIT` nearest samples of an output of `size`."""
    b, (h, w) = points.shape[0], size
    ri, ci = nearest_index(h, FIT[0]), nearest_index(w, FIT[1])
    pl = points.reshape(b, -1, 3)
    ax_u, ax_v = plane_axes(w, h, w / h)  # the uv grid at the nearest samples only, not at every pixel
    uu, vv = np.meshgrid(ax_u[ci], ax_v[ri], indexing="xy")
    ul = np.stack((uu, vv), -1).reshape(-1, 2)
    keep = mask.reshape(b, -1)
    fd = None if focal is None else np.asarray(focal, np.float64)
    pd, ud = pl.astype(np.float64), ul.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):  # z + s = 0: an infinite cost, rejected
        items = [solve_shift_item(ud[keep[i]], pd[i][keep[i]], None if fd is None else float(fd[i])) for i in range(b)]
    few = keep.sum(1) < 2  # noqa: PLR2004 - upstream: fewer than 2 points -> focal 1, shift 0
    shift = np.where(few, 0.0, np.asarray(items, np.float64)).astype(np.float32)
    if fd is None:
        p = pl[..., :2] / (pl[..., 2:] + shift[:, None, None])
        wf = keep[..., None].astype(np.float32)
        f = (p * ul.astype(np.float32) * wf).sum((1, 2)) / (p * p * wf).sum((1, 2))
        f = np.where(few, np.float32(1), f).astype(np.float32)
    else:
        f = fd.astype(np.float32)
    return f, shift


def check_camera(k: np.ndarray | None, h: int, w: int) -> None:
    """Reject given intrinsics `[B, 3, 3]` that MoGe's camera (fx only, square pixels, centred centre) cannot follow."""
    if k is None:
        return
    fx, fy, skew, cx, cy = k[:, 0, 0], k[:, 1, 1], k[:, 0, 1], k[:, 0, 2], k[:, 1, 2]
    off = (
        (np.abs(fy - fx) > _FY_TOL * np.abs(fx))
        | (np.abs(skew) > _FY_TOL * np.abs(fx))
        | (np.abs(cx - (w - 1) / 2) > _CENTRE_TOL * w)
        | (np.abs(cy - (h - 1) / 2) > _CENTRE_TOL * h)
    )
    if bool(off.any()):
        i = int(np.flatnonzero(off)[0])
        msg = (
            f"MoGe uses only fx of the intrinsics (square pixels, principal point at the image centre); intrinsics "
            f"{i} have fx={float(fx[i]):g}, fy={float(fy[i]):g}, skew={float(skew[i]):g}, "
            f"principal point ({float(cx[i]):g}, {float(cy[i]):g}) for a {h}x{w} image "
            f"(centre ({(w - 1) / 2:g}, {(h - 1) / 2:g})); "
            "crop the image so the principal point is centred, or pass K with fy = fx and the centre"
        )
        raise InputError(msg)


def finish(
    maps: np.ndarray, scale: np.ndarray, size: Sequence[int], k: np.ndarray | None, *, normals: bool
) -> dict[str, np.ndarray]:
    """Network maps at the output size (float32 NHWC: `(x/z, y/z, log z)`, mask logit, [normals]) -> the results."""
    h, w = size
    b = maps.shape[0]
    a = w / h
    ri, ci = nearest_index(h, FIT[0]), nearest_index(w, FIT[1])
    low = maps[:, ri][:, :, ci]  # the fit reads these samples only: no full-resolution point map for it
    z = np.exp(low[..., 2:3])
    focal = None if k is None else (a / (1 + a * a) ** 0.5 * 2 * k[:, 0, 0] / w).astype(np.float32)  # upstream fov_x
    focal, shift = _fit(np.concatenate([low[..., :2] * z, z], -1), low[..., 3] > 0, (h, w), focal)
    fx = (focal / 2 * (1 + a * a) ** 0.5 / a * w).astype(np.float32)  # pixels
    fy = (focal / 2 * (1 + a * a) ** 0.5 * h).astype(np.float32)
    u = (np.arange(w, dtype=np.float32) + np.float32(0.5 - w / 2))[None, None, :] / fx[:, None, None]
    v = (np.arange(h, dtype=np.float32) + np.float32(0.5 - h / 2))[None, :, None] / fy[:, None, None]
    depth, valid = np.empty((b, h, w), np.float32), np.empty((b, h, w), bool)
    points = np.empty((b, h, w, 3), np.float32)
    unit = np.empty((b, h, w, 3), np.float32) if normals else None
    rows = max(_BAND // w, 1)
    for y in range(0, h, rows):
        band, m = slice(y, y + rows), maps[:, y : y + rows]
        d = np.exp(m[..., 2:3])[..., 0] + shift[:, None, None]
        valid[:, band] = (m[..., 3] > 0) & (d > 0)  # sigmoid > 0.5
        d *= scale[:, None, None]
        depth[:, band] = d
        points[:, band, :, 0], points[:, band, :, 1], points[:, band, :, 2] = u * d, v[:, band] * d, d
        if unit is not None:
            n = m[..., 4:7]
            unit[:, band] = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), np.float32(1e-12))
    res = {"depth": depth, "points": points, "mask": valid}
    kk = np.zeros((b, 3, 3), np.float32)  # the camera of the points, also for given K
    kk[:, 0, 0], kk[:, 1, 1], kk[:, 0, 2], kk[:, 1, 2], kk[:, 2, 2] = fx, fy, (w - 1) / 2, (h - 1) / 2, 1
    res["intrinsics"] = kk
    if unit is not None:
        res["normals"] = unit
    return res
