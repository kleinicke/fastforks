"""Depth maps of posed views -> one surface: consistency filter, TSDF fusion on a dense grid, marching cubes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.image import to_rgb_batch
from fastforks._core.lazy import lazy
from fastforks.multiview._api import MultiViewResult, unproject
from fastforks.shared.percentile import percentiles
from fastforks.stereo.geometry.mesh import Mesh, marching_cubes

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from fastforks._core.image import ImageLike
else:
    torch = lazy("torch")
__all__ = ["fuse"]

_RESOLUTION = 256  # default voxels along the longest side of the bounds
_MAX_VOXELS = 2**27  # 20 bytes each with colours: 2.7 GB
_CPU_CHUNK = 2**19  # voxels projected at once, to bound the per-view intermediates
_DEVICE_CHUNK = 2**20
_NEIGHBOURS = 8  # views compared by the consistency filter (nearest camera centres)
_ArrayLike: TypeAlias = "np.ndarray | torch.Tensor"  # a string: importing this module does not import torch


def fuse(  # noqa: PLR0913
    depth: MultiViewResult | _ArrayLike,
    intrinsics: _ArrayLike | None = None,
    cam_to_world: _ArrayLike | None = None,
    *,
    images: ImageLike | None = None,
    mask: _ArrayLike | None = None,
    voxel_size: float | None = None,
    bounds: Sequence[Sequence[float]] | None = None,
    truncation: float = 3.0,
    min_weight: float = 1.0,
    min_agree: int = 1,
    tolerance: float = 0.01,
) -> Mesh:
    """Fuse the depth maps of posed views into one coloured surface (TSDF fusion + marching cubes).

    Each view's depth is first checked against its nearest views (up to 8 by camera centre): a pixel is kept when its
    3D point lands within `tolerance` (relative depth) of the depth seen by at least `min_agree` of them. The kept
    depths are fused into a truncated signed distance field on a dense voxel grid (in chunks, on the depth's device)
    and the zero level is meshed where at least `min_weight` views observed it. The result is in the world frame of
    `cam_to_world` and its units; outward faces, not watertight where the scene was not seen.

    Works with any posed depth: a `MultiViewResult` (feed-forward models such as `mapanything-apache`, or calibrated
    MVS), metric depth of a stereo rig or mono depth with known cameras. `mesh.remove_islands(n)` drops floating bits.

    Args:
        depth: A `MultiViewResult` (its depth, intrinsics, cam_to_world, mask and input images), or z-depth maps
            `[V, H, W]` (numpy or torch; the mesh is on its device). Non-finite or non-positive depth is ignored.
        intrinsics: `[V, 3, 3]` or `[3, 3]` OpenCV pixel matrices (arrays only).
        cam_to_world: `[V, 4, 4]` camera-to-world matrices with OpenCV axes (arrays only).
        images: Colours of the views (arrays only): `[V, H, W, 3]` or `[V, 3, H, W]`, uint8 or float in `[0, 1]`.
        mask: Optional `[V, H, W]` bool of the pixels to use (with a `MultiViewResult`: and its `mask`).
        voxel_size: Edge of a voxel in world units (default: the longest side of the bounds / 256).
        bounds: `((x0, y0, z0), (x1, y1, z1))` box to mesh in world units (default: 0.5 % to 99.5 % of the kept
            points per axis, plus the truncation band).
        truncation: Half-width of the signed-distance band in voxels.
        min_weight: Views that must have observed a voxel for it to be meshed (raise it for noisy depth; Open3D
            uses 3, which leaves sparse view sets empty).
        min_agree: Neighbour views a pixel must agree with to be kept (0: no filter, e.g. for a single view).
        tolerance: Relative depth difference that still agrees (0.01 = 1 %).

    Returns:
        The surface as a `Mesh` with vertex colours (if the views have images); empty if no surface was found.

    Raises:
        InputError: Missing cameras, shapes that do not match, invalid options, no depth left after the filter, or a
            grid of more than 2**27 voxels (pass a larger `voxel_size` or smaller `bounds`).
    """
    d, k, c2w, rgb, valid = _views(depth, intrinsics, cam_to_world, images, mask)
    _check_options(truncation, min_weight, min_agree, tolerance, len(d))
    points = None
    if min_agree:
        points = unproject(d, k, c2w)
        valid &= _consistent(d, k, c2w, points, valid, min_agree, tolerance)
    if not bool(valid.any()):
        msg = "no depth left to fuse: no valid pixel passed the mask and the consistency filter (lower min_agree=?)"
        raise InputError(msg)
    # Automatic bounds reuse the very same world points as the consistency filter.
    if bounds is None:
        if points is None:
            points = unproject(d, k, c2w)
        points = points[valid].cpu()
    lo, size, shape = _grid(points, d.device, voxel_size, bounds, truncation)
    del points
    tsdf, weight, color = _integrate(d, k, c2w, rgb, valid, lo, size, shape, truncation * size)
    return marching_cubes(-tsdf, 0.0, spacing=(size,) * 3, origin=lo.tolist(), mask=weight >= min_weight, colors=color)


def _views(
    depth: MultiViewResult | _ArrayLike,
    intrinsics: _ArrayLike | None,
    cam_to_world: _ArrayLike | None,
    images: ImageLike | None,
    mask: _ArrayLike | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Depth `[V, H, W]`, intrinsics `[V, 3, 3]`, cam_to_world `[V, 4, 4]` (float32), colours, valid pixels."""
    masks = [mask]
    if isinstance(depth, MultiViewResult):
        if intrinsics is not None or cam_to_world is not None or images is not None:
            msg = "a MultiViewResult has its cameras and images; intrinsics=, cam_to_world=, images= are for arrays"
            raise InputError(msg)
        if depth.depth is None or depth.intrinsics is None or depth.cam_to_world is None:
            msg = f"{depth.model} returned no depth with intrinsics and cam_to_world: nothing to fuse"
            raise InputError(msg)
        rgb, masks = depth.__dict__.get("_image"), [depth.mask, mask]
        d, intrinsics, cam_to_world = depth.depth, depth.intrinsics, depth.cam_to_world
    else:
        d = _tensor(depth)
        if intrinsics is None or cam_to_world is None:
            msg = "fuse needs intrinsics= and cam_to_world= with depth arrays"
            raise InputError(msg)
        rgb = None if images is None else to_rgb_batch(images, d.device)
    if d.ndim != 3 or not d.dtype.is_floating_point:  # noqa: PLR2004
        msg = f"depth must be [V, H, W] float maps, got {d.dtype} {tuple(d.shape)}"
        raise InputError(msg)
    d = d.float()
    v, h, w = d.shape
    k, c2w = _tensor(intrinsics).to(d.device, torch.float32), _tensor(cam_to_world).to(d.device, torch.float32)
    k = k.expand(v, 3, 3) if k.shape == (3, 3) else k
    if k.shape != (v, 3, 3) or c2w.shape != (v, 4, 4):
        got = f"got {tuple(k.shape)} and {tuple(c2w.shape)}"
        msg = f"{v} depth maps need intrinsics [{v}, 3, 3] and cam_to_world [{v}, 4, 4], {got}"
        raise InputError(msg)
    if rgb is not None and tuple(rgb.shape) != (v, 3, h, w):
        msg = f"images {tuple(rgb.shape)} do not match the depth maps {(v, h, w)}"
        raise InputError(msg)
    valid = torch.isfinite(d) & (d > 0)
    for m in (_tensor(m) for m in masks if m is not None):
        if m.dtype != torch.bool or tuple(m.shape) != (v, h, w):
            msg = f"mask must be [{v}, {h}, {w}] bool, got {m.dtype} {tuple(m.shape)}"
            raise InputError(msg)
        valid &= m.to(d.device)
    return d, k, c2w, None if rgb is None else _unit_rgb(rgb.to(d.device)), valid


def _unit_rgb(rgb: torch.Tensor) -> torch.Tensor:
    """float32 colours in `[0, 1]` (a result keeps 8-bit photos as uint8)."""
    return rgb / 255.0 if rgb.dtype == torch.uint8 else rgb.float()


def _tensor(x: _ArrayLike) -> torch.Tensor:
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(x))


def _check_options(truncation: float, min_weight: float, min_agree: int, tolerance: float, views: int) -> None:
    if not (math.isfinite(truncation) and truncation >= 1):
        msg = f"truncation must be >= 1 voxel, got {truncation!r}"
        raise InputError(msg)
    if not (math.isfinite(min_weight) and min_weight > 0):
        msg = f"min_weight must be > 0 views, got {min_weight!r}"
        raise InputError(msg)
    if isinstance(min_agree, bool) or not isinstance(min_agree, int) or not 0 <= min_agree < views:
        msg = f"min_agree must be an int in 0..{views - 1} (the other views; 0 turns the filter off), got {min_agree!r}"
        raise InputError(msg)
    if not (math.isfinite(tolerance) and tolerance > 0):
        msg = f"tolerance must be a relative depth difference > 0, got {tolerance!r}"
        raise InputError(msg)


def _project(
    p: torch.Tensor, k: torch.Tensor, c2w: torch.Tensor, h: int, w: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """z-depth of world points `[N, 3]` in one view, the flat index of their nearest pixel, and whether it exists."""
    pc = (p - c2w[:3, 3]) @ c2w[:3, :3]  # R^T (p - t)
    z = pc[:, 2]
    u = torch.round(k[0, 0] * pc[:, 0] / z + k[0, 1] * pc[:, 1] / z + k[0, 2])
    v = torch.round(k[1, 1] * pc[:, 1] / z + k[1, 2])
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)  # NaN compares False
    idx = torch.where(inside, v * w + u, 0).long()
    return z, idx, inside


def _consistent(  # noqa: PLR0913, PLR0917
    d: torch.Tensor,
    k: torch.Tensor,
    c2w: torch.Tensor,
    points: torch.Tensor,
    valid: torch.Tensor,
    min_agree: int,
    tol: float,
) -> torch.Tensor:
    """Pixels whose point agrees with the depth of at least `min_agree` of the nearest views."""
    v, h, w = d.shape
    centres = c2w[:, :3, 3]
    dist = torch.cdist(centres, centres).fill_diagonal_(torch.inf)  # never itself, even next to a same-centre view
    order = dist.argsort(dim=1)[:, : min(_NEIGHBOURS, v - 1)].tolist()
    points = points.reshape(v, -1, 3)
    flat_d, flat_valid = d.reshape(v, -1), valid.reshape(v, -1)
    keep = torch.zeros_like(flat_valid)
    for i in range(v):
        count = torch.zeros(h * w, dtype=torch.int32, device=d.device)
        for j in order[i]:
            z, idx, inside = _project(points[i], k[j], c2w[j], h, w)
            seen = flat_d[j][idx]
            count += (inside & flat_valid[j][idx] & ((seen - z).abs() <= tol * z)).int()
        keep[i] = flat_valid[i] & (count >= min_agree)
    return keep.reshape(v, h, w)


def _grid(
    pts: torch.Tensor | None,
    device: torch.device,
    voxel_size: float | None,
    bounds: Sequence[Sequence[float]] | None,
    truncation: float,
) -> tuple[torch.Tensor, float, tuple[int, int, int]]:
    """Grid origin (world), voxel size and shape."""
    if bounds is not None:
        b = torch.as_tensor(np.asarray(bounds, dtype=np.float64))
        if b.shape != (2, 3) or not bool(torch.isfinite(b).all()) or not bool((b[1] > b[0]).all()):
            msg = f"bounds must be ((x0, y0, z0), (x1, y1, z1)) with x0 < x1, y0 < y1, z0 < z1, got {bounds!r}"
            raise InputError(msg)
        lo, hi = b[0], b[1]
    else:
        assert pts is not None  # noqa: S101 - collected by fuse for automatic bounds
        if len(pts) > 2**20:  # quantiles of a fixed sample
            gen = torch.Generator(pts.device).manual_seed(0)
            pts = pts[torch.randperm(len(pts), generator=gen, device=pts.device)[: 2**20]]
        # Keep the sampled points and rank interpolation in float64 on the CPU.
        pts = pts.double()
        q = percentiles(pts.T, pts.new_tensor([0.005, 0.995]))
        lo, hi = q[0], q[1]
    if voxel_size is None:
        size = float((hi - lo).max()) / _RESOLUTION
        if not size > 0:
            msg = "the kept points span no volume: pass bounds= and voxel_size="
            raise InputError(msg)
    elif not (math.isfinite(voxel_size) and voxel_size > 0):
        msg = f"voxel_size must be > 0, got {voxel_size!r}"
        raise InputError(msg)
    else:
        size = float(voxel_size)
    if bounds is None:
        lo, hi = lo - (truncation + 1) * size, hi + (truncation + 1) * size
    shape = tuple(int(n) + 1 for n in torch.ceil((hi - lo) / size).tolist())
    if math.prod(shape) > _MAX_VOXELS:
        msg = f"a grid of {shape} voxels is over 2**27: pass a larger voxel_size (now {size:.4g}) or bounds="
        raise InputError(msg)
    return lo.float().to(device), size, shape  # ty: ignore[invalid-return-type]


def _integrate(  # noqa: PLR0913, PLR0917
    d: torch.Tensor,
    k: torch.Tensor,
    c2w: torch.Tensor,
    rgb: torch.Tensor | None,
    valid: torch.Tensor,
    lo: torch.Tensor,
    size: float,
    shape: tuple[int, int, int],
    trunc: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Running-average TSDF (1 in front, -1 behind the surface), observation counts and colours on the grid."""
    v, h, w = d.shape
    dev = d.device
    tsdf = torch.ones(shape, device=dev)
    weight = torch.zeros(shape, device=dev)
    color = None if rgb is None else torch.zeros((*shape, 3), device=dev)
    flat_d, flat_valid = d.reshape(v, -1), valid.reshape(v, -1)
    flat_rgb = None if rgb is None else rgb.reshape(v, 3, -1).transpose(1, 2)
    plane = shape[1] * shape[2]
    limit = _CPU_CHUNK if dev.type == "cpu" else _DEVICE_CHUNK
    step = max(1, limit // plane)
    # Scale each axis once. The dense grid needs only the final XYZ triplets.
    y = torch.arange(shape[1], device=dev).float() * size + lo[1]
    z_axis = torch.arange(shape[2], device=dev).float() * size + lo[2]
    for a in range(0, shape[0], step):
        b = min(a + step, shape[0])
        x = torch.arange(a, b, device=dev).float() * size + lo[0]
        p = torch.stack(torch.meshgrid(x, y, z_axis, indexing="ij"), -1).reshape(-1, 3)
        t, wt = tsdf[a:b].reshape(-1), weight[a:b].reshape(-1)
        c = None if color is None else color[a:b].reshape(-1, 3)
        for view in range(v):
            z, idx, inside = _project(p, k[view], c2w[view], h, w)
            sdf = flat_d[view].index_select(0, idx) - z
            use = inside & flat_valid[view].index_select(0, idx) & (sdf > -trunc)
            new_w = wt + use
            divisor = new_w.clamp(min=1)
            t.copy_(torch.where(use, (t * wt + (sdf / trunc).clamp(max=1)) / divisor, t))
            if c is not None and flat_rgb is not None:
                mixed = (c * wt[:, None] + flat_rgb[view][idx]) / divisor[:, None]
                c.copy_(torch.where(use[:, None], mixed, c))
            wt.copy_(new_w)
    return tsdf, weight, color
