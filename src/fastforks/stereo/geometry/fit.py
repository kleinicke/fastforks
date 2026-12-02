"""Fits on 3D points and depth maps: Sim(3) alignment, robust scale/shift, planes, oriented boxes, triangulation.

Plain PyTorch on any device (tensors, numpy arrays or nested lists in, tensors on the input's device out); the
examples are in `fastforks.stereo.geometry`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr

if TYPE_CHECKING:
    import torch
else:
    torch = lazy("torch")

__all__ = [
    "OrientedBox",
    "Plane",
    "ScaleShift",
    "Sim3",
    "fit_plane",
    "fit_scale_shift",
    "oriented_box",
    "triangulate",
    "umeyama",
]

_SEED = 0
_HUBER = 1.345  # Huber and Tukey constants in robust standard deviations (95 % efficiency on Gaussian residuals)
_TUKEY = 4.685
_MAD = 1.4826  # median absolute deviation -> standard deviation of a Gaussian
_PLANE_SAMPLES = 1024  # 3-point plane hypotheses
_PLANE_SUBSET = 4096  # points every hypothesis is scored on; the best few are scored on all
_PLANE_TOP = 8


def _points(x: object, name: str, dim: int = 3) -> torch.Tensor:
    """`x` as a float tensor `[..., dim]` (tensor, numpy array or nested list)."""
    try:
        t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    except (TypeError, ValueError, RuntimeError) as e:
        msg = f"{name} must be a tensor, numpy array or nested list of numbers, got {type(x).__name__}"
        raise InputError(msg) from e
    if t.dim() < 1 or t.shape[-1] != dim:
        msg = f"{name} must be [..., {dim}], got {tuple(t.shape)}"
        raise InputError(msg)
    return t if t.is_floating_point() else t.float()


def _mask(mask: object, shape: torch.Size, device: torch.device) -> torch.Tensor:
    """`mask` (`None`: all true) as a bool tensor of `shape` on `device`."""
    if mask is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    m = mask if isinstance(mask, torch.Tensor) else torch.as_tensor(mask)
    if m.dtype != torch.bool or m.shape != shape:
        msg = f"mask must be bool {tuple(shape)}, got {m.dtype} {tuple(m.shape)}"
        raise InputError(msg)
    return m.to(device)


def _valid_rows(points: torch.Tensor, mask: object) -> torch.Tensor:
    """The finite rows `[M, 3]` of points `[..., 3]` inside `mask` (`[...]` bool)."""
    finite = torch.isfinite(points).all(-1)
    return points[finite & _mask(mask, finite.shape, points.device)]


def _work_dtype(device: torch.device) -> torch.dtype:
    """float64 for the small solves, float32 where the device has no float64 (MPS)."""
    return torch.float32 if device.type == "mps" else torch.float64


# ---------------------------------------------------------------------------------------------------------------------
# Similarity transforms


@dataclass(frozen=True)
class Sim3:
    """A similarity transform `y = scale * R @ x + t` (per item of a batch: leading dims on every field).

    Attributes:
        scale: `[]` (`[B]`) positive scale (1 for `umeyama(..., scale=False)`).
        R: Rotation `[3, 3]` (`[B, 3, 3]`), determinant +1.
        t: Translation `[3]` (`[B, 3]`).
        rmse: `[]` (`[B]`) root mean square distance of the aligned source to the target (weighted).
    """

    scale: torch.Tensor
    R: torch.Tensor
    t: torch.Tensor
    rmse: torch.Tensor

    __repr__ = short_repr

    def apply(self, points: torch.Tensor) -> torch.Tensor:
        """`scale * R @ x + t` of `points` `[N, 3]` (`[B, N, 3]` for a batch; any further `[..., 3]` shape).

        Args:
            points: The points to transform.
        """
        p = _points(points, "points").to(self.R)
        r, s, t = self.R, self.scale, self.t
        lead = r.shape[:-2]
        flat = p.reshape(*lead, -1, 3)
        out = s[..., None, None] * flat @ r.transpose(-1, -2) + t[..., None, :]
        return out.reshape(p.shape)

    @property
    def matrix(self) -> torch.Tensor:
        """The `[4, 4]` (`[B, 4, 4]`) homogeneous matrix `[[s R, t], [0, 1]]`."""
        m = torch.zeros(*self.R.shape[:-2], 4, 4, dtype=self.R.dtype, device=self.R.device)
        m[..., :3, :3] = self.scale[..., None, None] * self.R
        m[..., :3, 3] = self.t
        m[..., 3, 3] = 1
        return m


def umeyama(
    source: torch.Tensor, target: torch.Tensor, *, scale: bool = True, weights: torch.Tensor | None = None
) -> Sim3:
    """Least-squares similarity (Umeyama 1991) mapping `source` onto `target` points, one set or a batch.

    Args:
        source: Points `[N, 3]` or `[B, N, 3]` (tensor, numpy array or list); `N >= 3`, not all collinear.
        target: The corresponding points, same shape.
        scale: Fit the scale (Sim(3)); `False` fits a rigid transform (scale 1, Kabsch).
        weights: Optional non-negative weights `[N]` / `[B, N]` (e.g. an inlier mask as float).

    Returns:
        The `Sim3` with `target ~ scale * R @ source + t`.

    Raises:
        InputError: Shapes differ, fewer than 3 points, or negative / all-zero weights.
    """
    a, b = _points(source, "source"), _points(target, "target")
    b = b.to(a.device)
    if a.shape != b.shape or a.dim() not in {2, 3} or a.shape[-2] < 3:  # noqa: PLR2004 - [N, 3] / [B, N, 3]
        got = f"{tuple(a.shape)} {tuple(b.shape)}"
        msg = f"source and target must be [N, 3] or [B, N, 3] of one shape with N >= 3, got {got}"
        raise InputError(msg)
    dtype = _work_dtype(a.device)
    a, b = a.to(dtype), b.to(dtype)
    w = torch.ones(a.shape[:-1], dtype=dtype, device=a.device)
    if weights is not None:
        w = (weights if isinstance(weights, torch.Tensor) else torch.as_tensor(weights)).to(a)
    if w.shape != a.shape[:-1] or bool((w < 0).any()) or bool((w.sum(-1) <= 0).any()):
        msg = f"weights must be non-negative {tuple(a.shape[:-1])} with a positive sum, got {tuple(w.shape)}"
        raise InputError(msg)
    w = w / w.sum(-1, keepdim=True)
    mu_a, mu_b = (w[..., None] * a).sum(-2), (w[..., None] * b).sum(-2)
    da, db = a - mu_a[..., None, :], b - mu_b[..., None, :]
    cov = torch.einsum("...n,...ni,...nj->...ij", w, db, da)
    u, sig, vh = torch.linalg.svd(cov)
    d = torch.ones_like(sig)
    d[..., 2] = torch.sign(torch.linalg.det(u) * torch.linalg.det(vh))
    r = u @ (d[..., :, None] * vh)
    var_a = (w * (da * da).sum(-1)).sum(-1)
    s = (sig * d).sum(-1) / var_a.clamp_min(1e-300) if scale else torch.ones_like(var_a)
    t = mu_b - s[..., None] * (r @ mu_a[..., None])[..., 0]
    res = s[..., None, None] * a @ r.transpose(-1, -2) + t[..., None, :] - b
    rmse = (w * (res * res).sum(-1)).sum(-1).sqrt()
    out = torch.float32
    return Sim3(s.to(out), r.to(out), t.to(out), rmse.to(out))


# ---------------------------------------------------------------------------------------------------------------------
# Scale and shift


@dataclass(frozen=True)
class ScaleShift:
    """`target ~ scale * source + shift`, e.g. a relative depth map aligned to metric depth.

    Attributes:
        scale: `[]` float32.
        shift: `[]` float32 (0 for `fit_scale_shift(..., shift=False)`).
        inliers: Bool of the input's shape: values whose residual is within 3 robust standard deviations
            (false outside `mask` and where either input is not finite).
    """

    scale: torch.Tensor
    shift: torch.Tensor
    inliers: torch.Tensor

    __repr__ = short_repr

    def apply(self, values: torch.Tensor) -> torch.Tensor:
        """`scale * values + shift`.

        Args:
            values: Any tensor on the fit's device (e.g. the full relative depth map).
        """
        return self.scale * values + self.shift


def fit_scale_shift(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    shift: bool = True,
    iterations: int = 10,
) -> ScaleShift:
    """Robust least-squares `target ~ scale * source + shift` (IRLS), e.g. to align relative depth to metric.

    Starts from the ordinary least-squares fit and reweights with the Huber loss for the first half of the
    iterations, Tukey's biweight for the rest (constants 1.345 and 4.685 robust standard deviations, from the median
    absolute deviation of the residuals), so a minority of wrong targets (sky, edges, sparse-depth outliers) does
    not move the fit. For a model whose output is affine-invariant *inverse* depth, fit
    in inverse depth (`1 / target`) and invert after `apply`.

    Args:
        source: Values of any shape (tensor, numpy array or list), e.g. a relative depth map `[H, W]`.
        target: Reference values of the same shape (e.g. sparse metric depth; non-finite entries are ignored).
        mask: Optional bool of the same shape: the values to fit on.
        shift: Fit the shift; `False` fits the scale only (`target ~ scale * source`).
        iterations: Reweighting iterations (0: plain least squares).

    Returns:
        The `ScaleShift`.

    Raises:
        InputError: Shapes differ, or fewer than 2 usable values (1 with `shift=False`), or all sources equal.
    """
    x = source if isinstance(source, torch.Tensor) else torch.as_tensor(source)
    y = target if isinstance(target, torch.Tensor) else torch.as_tensor(target)
    y = y.to(x.device)
    if x.shape != y.shape:
        msg = f"source and target must have one shape, got {tuple(x.shape)} {tuple(y.shape)}"
        raise InputError(msg)
    dtype = _work_dtype(x.device)
    x, y = x.to(dtype), y.to(dtype)
    use = _mask(mask, x.shape, x.device) & torch.isfinite(x) & torch.isfinite(y)
    xs, ys = x[use], y[use]
    if xs.numel() < 1 + shift:
        msg = f"need at least {1 + shift} finite values to fit, got {xs.numel()}"
        raise InputError(msg)
    w = torch.ones_like(xs)
    for i in range(iterations + 1):
        sw = w.sum()
        if shift:
            mx, my = (w * xs).sum() / sw, (w * ys).sum() / sw
            var = (w * (xs - mx) ** 2).sum()
            if float(var) <= 0:
                msg = "all source values are equal: the scale is not observable"
                raise InputError(msg)
            a = (w * (xs - mx) * (ys - my)).sum() / var
            b = my - a * mx
        else:
            a, b = (
                (w * xs * ys).sum() / (w * xs * xs).sum().clamp_min(1e-300),
                torch.zeros((), dtype=dtype, device=x.device),
            )
        r = ys - a * xs - b
        sigma = (_MAD * r.abs().median()).clamp_min(1e-12 * ys.abs().max().clamp_min(1))
        if i < iterations // 2:  # Huber: convex, from the least-squares start
            w = (_HUBER * sigma / r.abs().clamp_min(1e-300)).clamp(max=1)
        elif i < iterations:  # Tukey's biweight: gross outliers get weight 0
            w = (1 - (r / (_TUKEY * sigma)) ** 2).clamp_min(0) ** 2
    inliers = torch.zeros_like(use)
    inliers[use] = r.abs() <= 3 * sigma  # ty: ignore[possibly-unresolved-reference]
    return ScaleShift(a.float(), b.float(), inliers)  # ty: ignore[possibly-unresolved-reference]


# ---------------------------------------------------------------------------------------------------------------------
# Planes and boxes


@dataclass(frozen=True)
class Plane:
    """A plane `normal . x + offset = 0` in the points' frame and units.

    Attributes:
        normal: Unit normal `[3]` float32, oriented towards the origin (the camera, for camera-frame points):
            `offset >= 0`.
        offset: `[]` float32, the distance of the origin from the plane.
        inliers: Bool of the input's leading shape (`[N]`, `[H, W]`): points within `threshold` of the plane.
        rmse: `[]` root mean square distance of the inliers.
    """

    normal: torch.Tensor
    offset: torch.Tensor
    inliers: torch.Tensor
    rmse: torch.Tensor

    __repr__ = short_repr

    def distance(self, points: torch.Tensor) -> torch.Tensor:
        """Signed distance `[...]` of `points` `[..., 3]` to the plane (positive on the origin's side).

        Args:
            points: Points in the plane's frame.
        """
        p = _points(points, "points").to(self.normal)
        return p @ self.normal + self.offset

    def project(self, points: torch.Tensor) -> torch.Tensor:
        """The closest points `[..., 3]` on the plane.

        Args:
            points: Points in the plane's frame.
        """
        p = _points(points, "points").to(self.normal)
        return p - self.distance(p)[..., None] * self.normal


def _pca_plane(p: torch.Tensor, w: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Least-squares plane `(normal [3], offset)` of points `[M, 3]` (float64) through their (weighted) centroid."""
    c = p.mean(0) if w is None else (w[:, None] * p).sum(0) / w.sum()
    d = p - c
    cov = d.T @ d if w is None else (w[:, None] * d).T @ d
    n = torch.linalg.eigh(cov).eigenvectors[:, 0]
    return n, -(n @ c)


def fit_plane(
    points: torch.Tensor, *, threshold: float, mask: torch.Tensor | None = None, samples: int = _PLANE_SAMPLES
) -> Plane:
    """RANSAC plane through 3D points (a floor, a wall, a table top), refit by PCA on the inliers.

    Args:
        points: `[N, 3]` or a point map `[H, W, 3]` (e.g. `DepthResult.points`; non-finite points are ignored).
        threshold: Inlier distance, in the points' units (e.g. 0.01 for 1 cm on metric points).
        mask: Optional bool `[N]` / `[H, W]`: the points to fit on (e.g. a segmentation mask).
        samples: 3-point hypotheses (seeded, deterministic); 1024 find a plane holding 20 % of the points with
            probability 0.9997, 30 % with 1 - 1e-12.

    Returns:
        The `Plane`; `inliers` has the leading shape of `points` and is false outside `mask`.

    Raises:
        InputError: Bad shapes, a non-positive threshold, fewer than 3 usable points or all points collinear.
    """
    p = _points(points, "points")
    if threshold <= 0:
        msg = f"threshold must be positive, got {threshold}"
        raise InputError(msg)
    lead = p.shape[:-1]
    finite = torch.isfinite(p).all(-1)
    use = finite & _mask(mask, finite.shape, p.device)
    dtype = _work_dtype(p.device)
    q = p[use].to(dtype)
    if q.shape[0] < 3:  # noqa: PLR2004
        msg = f"need at least 3 finite points to fit a plane, got {q.shape[0]}"
        raise InputError(msg)
    centre = q.mean(0)
    q = q - centre  # conditioning: hypotheses near the data
    gen = torch.Generator(q.device).manual_seed(_SEED)
    m = q.shape[0]
    idx = (torch.rand(samples, 3, generator=gen, device=q.device) * m).long()
    a, b, c = q[idx].unbind(1)
    n = torch.linalg.cross(b - a, c - a)
    norm = n.norm(dim=1)
    n = n / norm.clamp_min(1e-300)[:, None]
    d = -(n * a).sum(1)
    good = norm > 1e-12 * q.abs().max().clamp_min(1e-300) ** 2
    if not bool(good.any()):
        msg = "all points are collinear: no plane is defined"
        raise InputError(msg)
    sub = q[(torch.rand(min(m, _PLANE_SUBSET), generator=gen, device=q.device) * m).long()]
    count = ((sub @ n.T + d).abs() < threshold).sum(0).masked_fill(~good, -1)
    top = count.topk(min(_PLANE_TOP, samples)).indices
    full = ((q @ n[top].T + d[top]).abs() < threshold).sum(0)
    best = top[full.argmax()]
    normal, offset = n[best], d[best]
    for _ in range(3):  # PCA refit on the inliers
        inl = (q @ normal + offset).abs() < threshold
        if int(inl.sum()) < 3:  # noqa: PLR2004
            break
        normal, offset = _pca_plane(q[inl])
    inl = (q @ normal + offset).abs() < threshold
    offset = offset - normal @ centre  # back to the input frame
    sign = torch.where(offset < 0, -1.0, 1.0).to(dtype)
    normal, offset = normal * sign, offset * sign
    dist = (q + centre) @ normal + offset
    rmse = dist[inl].square().mean().sqrt() if bool(inl.any()) else torch.zeros((), dtype=dtype, device=q.device)
    inliers = torch.zeros(lead, dtype=torch.bool, device=p.device)
    inliers[use] = inl
    return Plane(normal.float(), offset.float(), inliers, rmse.float())


@dataclass(frozen=True)
class OrientedBox:
    """A box around points, aligned with their principal axes.

    Attributes:
        center: `[3]` float32, the box centre.
        axes: `[3, 3]` float32, rows are the unit box axes (longest extent first), a right-handed frame.
        size: `[3]` float32, the edge lengths along `axes`.
    """

    center: torch.Tensor
    axes: torch.Tensor
    size: torch.Tensor

    __repr__ = short_repr

    @property
    def volume(self) -> torch.Tensor:
        """`[]` the product of the edge lengths."""
        return self.size.prod()

    def corners(self) -> torch.Tensor:
        """The 8 corners `[8, 3]` (bit `k` of the corner index: the sign along `axes[k]`)."""
        signs = torch.tensor(
            [[(i >> k & 1) * 2 - 1 for k in range(3)] for i in range(8)], dtype=self.size.dtype, device=self.size.device
        )
        return self.center + (signs * self.size / 2) @ self.axes


def oriented_box(
    points: torch.Tensor, *, mask: torch.Tensor | None = None, up: torch.Tensor | None = None
) -> OrientedBox:
    """PCA-oriented bounding box of 3D points (e.g. the points of a segmented object).

    Args:
        points: `[N, 3]` or a point map `[H, W, 3]`; non-finite points are ignored.
        mask: Optional bool `[N]` / `[H, W]`: the points to enclose.
        up: Optional unit vector `[3]` (e.g. a floor `Plane.normal`): one box axis is kept along it, the other two
            are the edges of the smallest rectangle around the points projected on the floor (a box standing on
            the plane; `size[0] >= size[1]`).

    Returns:
        The `OrientedBox` (tight along its axes: every point is inside).

    Raises:
        InputError: Bad shapes or no usable point.
    """
    p = _points(points, "points")
    q = _valid_rows(p, mask).to(_work_dtype(p.device))
    if q.shape[0] == 0:
        msg = "no finite point to enclose"
        raise InputError(msg)
    c = q.mean(0)
    d = q - c
    if up is None:
        axes = torch.linalg.eigh(d.T @ d).eigenvectors.flip(1).T  # rows, largest variance first
    else:
        u = _points(up, "up").to(q).reshape(3)
        u = u / u.norm().clamp_min(1e-300)
        a = torch.linalg.eigh(torch.eye(3, dtype=q.dtype, device=q.device) - torch.outer(u, u)).eigenvectors[:, 1:].T
        xy = d @ a.T  # the points on the floor, in a basis of it
        c2, s2 = _footprint(xy)
        e1 = c2 * a[0] + s2 * a[1]
        axes = torch.stack((e1, torch.linalg.cross(u, e1), u))
    if torch.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    local = d @ axes.T
    lo, hi = local.min(0).values, local.max(0).values
    center = c + ((lo + hi) / 2) @ axes
    size = hi - lo
    if up is None:  # longest first (eigh orders by variance, not extent)
        order = size.argsort(descending=True)
        axes, size = axes[order], size[order]
        if torch.linalg.det(axes) < 0:
            axes[2] = -axes[2]
    return OrientedBox(center.float(), axes.float(), size.float())


def _footprint(xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`(cos, sin)` of the long edge of the smallest-area rectangle around `[N, 2]` points.

    A grid of angles over a quarter turn, then a finer one around the best (error below 0.01 degrees); the optimum of
    the area is at a hull edge, which a principal axis misses when the visible points are lopsided (one side seen).
    Points inside the polygon of the extreme points in 16 directions cannot touch the rectangle and are dropped first.
    """
    t = torch.arange(16, dtype=xy.dtype, device=xy.device) * (math.pi / 8)
    poly = xy[(xy @ torch.stack((t.cos(), t.sin()))).argmax(0)]  # convex, counter-clockwise
    inside = torch.ones(xy.shape[0], dtype=torch.bool, device=xy.device)
    for a, b in zip(poly, poly.roll(-1, 0), strict=True):
        e, rel = b - a, xy - a
        inside &= e[0] * rel[:, 1] - e[1] * rel[:, 0] > 0
    xy = xy[~inside]
    best = torch.zeros((), dtype=xy.dtype, device=xy.device)
    for half, n in ((math.pi / 4, 180), (math.pi / 360, 100)):
        t = best + torch.linspace(-half, half, n, dtype=xy.dtype, device=xy.device)
        rot = torch.stack((t.cos(), t.sin()), 1)  # [n, 2] edge directions
        p, r = xy @ rot.T, xy @ torch.stack((-t.sin(), t.cos()), 1).T
        ext_p = p.amax(0) - p.amin(0)
        ext_r = r.amax(0) - r.amin(0)
        best = t[(ext_p * ext_r).argmin()]
    p = xy @ torch.stack((best.cos(), best.sin()))
    r = xy @ torch.stack((-best.sin(), best.cos()))
    if p.amax() - p.amin() < r.amax() - r.amin():  # the long edge first
        best = best + math.pi / 2
    return best.cos(), best.sin()


# ---------------------------------------------------------------------------------------------------------------------
# Triangulation


def triangulate(points: torch.Tensor, projections: torch.Tensor, *, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Linear (DLT) triangulation of pixel tracks seen by `V >= 2` calibrated cameras (Hartley-Zisserman 12.2).

    Each camera's rows are Hartley-normalised before the SVD, so pixel coordinates of any size are conditioned.

    Args:
        points: Pixels `[V, N, 2]`: track `n` as seen in view `v`.
        projections: Camera matrices `[V, 3, 4]` (`K [R | t]`, world to pixels; the same convention as `points`).
        mask: Optional bool `[V, N]`: which views see each track (at least 2 per track).

    Returns:
        World points `[N, 3]` float32 on the device of `points`; NaN for tracks seen in fewer than 2 views.

    Raises:
        InputError: Bad shapes.
    """
    x = _points(points, "points", 2)
    pm = projections if isinstance(projections, torch.Tensor) else torch.as_tensor(projections)
    pm = pm.to(x.device)
    if x.dim() != 3 or x.shape[0] < 2 or pm.shape != (x.shape[0], 3, 4):  # noqa: PLR2004
        msg = f"points must be [V, N, 2] with V >= 2 and projections [V, 3, 4], got {tuple(x.shape)} {tuple(pm.shape)}"
        raise InputError(msg)
    v_count, n = x.shape[:2]
    seen = torch.isfinite(x).all(-1)
    if mask is not None:
        seen &= _mask(mask, seen.shape, x.device)
    dtype = _work_dtype(x.device)
    x, pm = torch.nan_to_num(x.to(dtype)), pm.to(dtype)
    # Per-view normalisation T: pixels -> roughly unit coordinates; T P for the cameras.
    w = seen.to(dtype)[..., None]
    c = (x * w).sum(1) / w.sum(1).clamp_min(1)
    s = 1 / ((x - c[:, None]).norm(dim=-1) * seen).sum(1).div(seen.sum(1).clamp_min(1)).clamp_min(1e-12)
    xn = (x - c[:, None]) * s[:, None, None]
    tpm = pm.clone()
    tpm[:, :2] = (pm[:, :2] - c[..., None] * pm[:, 2:]) * s[:, None, None]
    # Rows x * P3 - P1, y * P3 - P2 per view: A [N, 2V, 4].
    rows = xn[..., None] * tpm[:, None, 2:, :] - tpm[:, None, :2, :]  # [V, N, 2, 4]
    rows = rows * seen[..., None, None]
    a = rows.permute(1, 0, 2, 3).reshape(n, 2 * v_count, 4)
    h = torch.linalg.eigh(a.transpose(1, 2) @ a).eigenvectors[..., 0]  # smallest eigenvalue
    out = h[:, :3] / h[:, 3:]
    out = torch.where((seen.sum(0) >= 2)[:, None] & torch.isfinite(out), out, torch.nan)  # noqa: PLR2004
    return out.float()
