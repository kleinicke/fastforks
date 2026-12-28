"""Bundle adjustment on the GPU: Levenberg-Marquardt with the Schur complement (plain PyTorch)."""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks._core.small_linalg import linalg

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    import torch
else:
    torch = lazy("torch")

__all__ = ["BundleAdjustment", "bundle_adjust", "read_bal", "reprojection_errors"]

_CAM = 9  # angle-axis (3), translation (3), focal length, k1, k2
_POSE = 6
_PAIR_CHUNK = 1 << 20  # point-sharing observation pairs per block of the reduced camera system
_MAX_CAMERAS = 2500  # the reduced camera system is dense: (9 C)^2 doubles


@dataclass(frozen=True)
class BundleAdjustment:
    """Result of `bundle_adjust`.

    Attributes:
        cameras: `[C, 9]` refined cameras (angle-axis, translation, focal length, k1, k2), float64.
        points: `[P, 3]` refined 3D points, float64.
        rmse: Reprojection error after the adjustment: root mean square distance in pixels over the observations.
        initial_rmse: The same before it.
        iterations: Accepted Levenberg-Marquardt steps.
        seconds: Wall time of the optimisation (after the data is on the device).
    """

    cameras: torch.Tensor
    points: torch.Tensor
    rmse: float
    initial_rmse: float
    iterations: int
    seconds: float

    __repr__ = short_repr


def _rotate(w: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation of `p [..., 3]` by the angle-axis vector `w [..., 3]`, differentiable at `w = 0`."""
    t2 = (w * w).sum(-1, keepdim=True)
    small = t2 < 1e-10  # noqa: PLR2004
    safe = torch.where(small, torch.ones_like(t2), t2)
    t = safe.sqrt()
    a = torch.where(small, 1 - t2 / 6, torch.sin(t) / t)
    b = torch.where(small, 0.5 - t2 / 24, (1 - torch.cos(t)) / safe)
    return (
        p * torch.cos(t).where(~small, 1 - t2 / 2)
        + a * torch.cross(w, p, dim=-1)
        + b * w * (w * p).sum(-1, keepdim=True)
    )


def _project(cam: torch.Tensor, pt: torch.Tensor) -> torch.Tensor:
    """Pixel `[..., 2]` (relative to the principal point, OpenCV axes) of the points `pt` in the cameras `cam`."""
    x = _rotate(cam[..., :3], pt) + cam[..., 3:6]
    xy = x[..., :2] / x[..., 2:3]
    r2 = (xy * xy).sum(-1, keepdim=True)
    return cam[..., 6:7] * (1 + cam[..., 7:8] * r2 + cam[..., 8:9] * r2 * r2) * xy


@functools.cache
def _jacobian() -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """The batched Jacobian of `_project` (built on first use: it needs torch)."""
    return torch.func.vmap(torch.func.jacrev(_project, argnums=(0, 1)))


def _mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched `a @ b` with a short inner dimension, as a sum of outer products (cuBLAS is ~10x slower on [N, 9, 3])."""
    out = a[..., :, :1] * b[..., :1, :]
    for k in range(1, a.shape[-1]):
        out.addcmul_(a[..., :, k : k + 1], b[..., k : k + 1, :])
    return out


def reprojection_errors(
    cameras: torch.Tensor,
    points: torch.Tensor,
    camera_index: torch.Tensor,
    point_index: torch.Tensor,
    observations: torch.Tensor,
) -> torch.Tensor:
    """`[M]` distances in pixels between the observations and the projected points."""
    r = _project(cameras[camera_index], points[point_index]) - observations
    return r.norm(dim=-1)


def _huber(s: torch.Tensor, delta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Huber cost and IRLS weight of the residual norms `s`."""
    big = s > delta
    cost = torch.where(big, delta * (s - delta / 2), s * s / 2)
    return cost, torch.where(big, delta / s.clamp_min(1e-12), torch.ones_like(s))


def bundle_adjust(  # noqa: C901, PLR0912, PLR0913, PLR0915 - the problem and the solver options
    cameras: torch.Tensor,
    points: torch.Tensor,
    camera_index: torch.Tensor,
    point_index: torch.Tensor,
    observations: torch.Tensor,
    *,
    refine_intrinsics: bool = True,
    fixed_cameras: Sequence[int] = (),
    loss: str = "huber",
    loss_scale: float = 1.0,
    iterations: int = 50,
    tolerance: float = 1e-8,
    device: str | torch.device | None = None,
) -> BundleAdjustment:
    """Refine cameras and 3D points to minimise the reprojection error (Levenberg-Marquardt + Schur complement).

    ```python
    from fastforks import matching

    ba = matching.bundle_adjust(cameras, points, camera_index, point_index, pixels)  # BAL layout, see read_bal
    ba.cameras, ba.points, ba.rmse
    ```

    The camera model is the one of the Bundle Adjustment in the Large (BAL) data sets (for synthetic data in OpenCV
    axes, x right, y down, z forward; `read_bal` converts BAL files): `X_c = R(w) X + t`,
    `u = f (1 + k1 r^2 + k2 r^4) X_c[:2] / X_c[2]` with `r` the norm of `X_c[:2] / X_c[2]`, the pixels `u` relative to
    the principal point. The Jacobians come from automatic differentiation, the reduced camera system (all cameras at
    once) is dense and solved with a Cholesky factorisation in float64, so it suits up to a couple of thousand cameras
    and any number of points.

    Args:
        cameras: `[C, 9]` initial cameras: angle-axis (3), translation (3), focal length in pixels, k1, k2.
        points: `[P, 3]` initial 3D points.
        camera_index: `[M]` camera of each observation.
        point_index: `[M]` point of each observation.
        observations: `[M, 2]` measured pixels relative to the principal point (`read_bal` converts the BAL files).
        refine_intrinsics: Also refine focal length and distortion (otherwise only the 6 pose parameters).
        fixed_cameras: Cameras that stay as they are (fix one or more to pin the coordinate frame; the damping holds the
            gauge otherwise).
        loss: `"huber"` or `"l2"`.
        loss_scale: Huber threshold in pixels.
        iterations: Maximum number of accepted steps.
        tolerance: Stop when a step reduces the cost by less than this fraction of it.
        device: Where to solve (default: CUDA if available).

    Returns:
        The `BundleAdjustment`.

    Raises:
        InputError: Inconsistent shapes, indices out of range, too many cameras or an unknown loss.
    """
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cam = torch.as_tensor(cameras).to(dev, torch.float64).clone()
    pts = torch.as_tensor(points).to(dev, torch.float64).clone()
    ci, pi = (torch.as_tensor(x).to(dev, torch.int64) for x in (camera_index, point_index))
    obs = torch.as_tensor(observations).to(dev, torch.float64)
    m = obs.shape[0]
    if cam.dim() != 2 or cam.shape[1] != _CAM or pts.dim() != 2 or pts.shape[1] != 3 or obs.shape != (m, 2):  # noqa: PLR2004
        msg = "cameras must be [C, 9], points [P, 3], observations [M, 2]"
        raise InputError(msg)
    if ci.shape != (m,) or pi.shape != (m,) or m == 0:
        msg = "camera_index and point_index need one entry per observation (at least one)"
        raise InputError(msg)
    n_cam, n_pt = cam.shape[0], pts.shape[0]
    if int(ci.min()) < 0 or int(ci.max()) >= n_cam or int(pi.min()) < 0 or int(pi.max()) >= n_pt:
        msg = "camera_index / point_index point outside the cameras / points"
        raise InputError(msg)
    if n_cam > _MAX_CAMERAS:
        msg = f"{n_cam} cameras: the dense reduced camera system supports up to {_MAX_CAMERAS}"
        raise InputError(msg)
    if loss not in {"huber", "l2"}:
        msg = f"loss {loss!r}: use 'huber' or 'l2'"
        raise InputError(msg)
    d = _CAM if refine_intrinsics else _POSE
    free = torch.ones(n_cam, dtype=torch.bool, device=dev)
    free[torch.as_tensor(list(fixed_cameras), dtype=torch.int64, device=dev)] = False

    # observation pairs that share a point (first < second): the Schur complement's off-diagonal blocks, mirrored below
    order = torch.argsort(pi)
    ci, pi, obs = ci[order], pi[order], obs[order]
    count = torch.bincount(pi, minlength=n_pt)
    after = (torch.cumsum(count, 0) - 1)[pi] - torch.arange(m, device=dev)  # later observations of the same point
    first = torch.repeat_interleave(torch.arange(m, device=dev), after)
    rank = torch.arange(first.numel(), device=dev) - torch.repeat_interleave(torch.cumsum(after, 0) - after, after)
    second = first + 1 + rank
    pair_key = ci[first] * n_cam + ci[second]

    def evaluate(c: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = _project(c[ci], p[pi]) - obs
        s = r.norm(dim=-1)
        if loss == "l2":
            return r, s, s * s / 2
        cost, _ = _huber(s, loss_scale)
        return r, s, cost

    r, s, cost_each = evaluate(cam, pts)
    cost = float(cost_each.sum())
    initial = float((s * s).mean().sqrt())
    lam, nu, accepted = 1e-4, 2.0, 0
    t0 = time.perf_counter()
    cmask = torch.ones(_CAM, dtype=torch.float64, device=dev)
    cmask[d:] = 0
    for _ in range(iterations * 4):
        jc, jp = _jacobian()(cam[ci], pts[pi])
        jc = jc * cmask * free[ci, None, None]
        w = torch.ones_like(s) if loss == "l2" else _huber(s, loss_scale)[1]
        jcw, jpw = jc * w[:, None, None], jp * w[:, None, None]
        u = torch.zeros(n_cam, _CAM, _CAM, dtype=torch.float64, device=dev).index_add_(0, ci, _mm(jcw.mT, jc))
        v = torch.zeros(n_pt, 3, 3, dtype=torch.float64, device=dev).index_add_(0, pi, _mm(jpw.mT, jp))
        wm = _mm(jcw.mT, jp)  # [M, 9, 3]
        gc = torch.zeros(n_cam, _CAM, dtype=torch.float64, device=dev).index_add_(0, ci, -(jcw * r[..., None]).sum(1))
        gp = torch.zeros(n_pt, 3, dtype=torch.float64, device=dev).index_add_(0, pi, -(jpw * r[..., None]).sum(1))
        du = torch.diagonal(u, dim1=1, dim2=2)
        dv = torch.diagonal(v, dim1=1, dim2=2)
        step = None
        while step is None:
            ud, vd = u.clone(), v.clone()
            idx = torch.arange(_CAM, device=dev)
            ud[:, idx, idx] += (
                lam * du.clamp_min(1e-9) + (~free)[:, None] + (idx >= d)[None, :]
            )  # fixed parameters: identity
            vd[:, torch.arange(3, device=dev), torch.arange(3, device=dev)] += lam * dv.clamp_min(1e-9)
            vinv = linalg.inv(vd)
            y = _mm(wm, vinv[pi])  # [M, 9, 3]
            bc = gc - torch.zeros_like(gc).index_add_(0, ci, (y * gp[pi][:, None]).sum(-1))
            s4 = torch.zeros(n_cam * n_cam, _CAM, _CAM, dtype=torch.float64, device=dev)
            for a in range(0, first.numel(), _PAIR_CHUNK):
                f, g = first[a : a + _PAIR_CHUNK], second[a : a + _PAIR_CHUNK]
                s4.index_add_(0, pair_key[a : a + _PAIR_CHUNK], _mm(y[f], wm[g].mT), alpha=-1)
            big = s4.view(n_cam, n_cam, _CAM, _CAM).permute(0, 2, 1, 3).reshape(n_cam * _CAM, n_cam * _CAM)
            big = big + big.T
            diag = ud.index_add_(0, ci, _mm(y, wm.mT), alpha=-1)  # the pairs of an observation with itself
            big.view(n_cam, _CAM, n_cam, _CAM).diagonal(dim1=0, dim2=2).add_(diag.permute(1, 2, 0))
            chol, info = linalg.cholesky_ex(big)
            if int(info) == 0:
                dc = linalg.cholesky_solve(bc.reshape(-1, 1), chol).reshape(n_cam, _CAM)
                back = torch.zeros_like(gp).index_add_(0, pi, (wm * dc[ci][..., None]).sum(1))
                dp = (vinv * (gp - back)[:, None]).sum(-1)
                new_cam, new_pts = cam + dc, pts + dp
                r2, s2, c2 = evaluate(new_cam, new_pts)
                new_cost = float(c2.sum())
                predicted = 0.5 * float(
                    ((lam * du * dc * dc).sum() + (lam * dv * dp * dp).sum()) + (dc * gc).sum() + (dp * gp).sum()
                )
                if new_cost < cost and predicted > 0:
                    gain = (cost - new_cost) / predicted
                    lam *= max(1 / 3, 1 - (2 * gain - 1) ** 3)
                    nu = 2.0
                    step = (new_cam, new_pts, r2, s2, new_cost)
                    continue
            lam *= nu
            nu *= 2
            if lam > 1e14:  # noqa: PLR2004 - no descent direction any more
                break
        if step is None:
            break
        cam, pts, r, s, new_cost = step
        accepted += 1
        done = cost - new_cost < tolerance * cost
        cost = new_cost
        if done or accepted >= iterations:
            break
    if dev.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    return BundleAdjustment(cam.cpu(), pts.cpu(), float((s * s).mean().sqrt()), initial, accepted, seconds)


def read_bal(path: str | Path, *, device: str | torch.device = "cpu") -> tuple[torch.Tensor, ...]:
    """Read a Bundle Adjustment in the Large problem (`.txt`, optionally `.bz2`) for `bundle_adjust`.

    Returns `(cameras [C, 9], points [P, 3], camera_index [M], point_index [M], observations [M, 2])`. BAL projects
    `-X / Z` and its cameras look along -z; the cameras stay as in the file and the observations change sign, which
    gives the same residuals with the projection of `bundle_adjust`.
    """
    import bz2  # noqa: PLC0415
    from pathlib import Path as _Path  # noqa: PLC0415

    p = _Path(path)
    with bz2.open(p, "rt") if p.suffix == ".bz2" else p.open() as fh:
        text = fh.read().split()
    n_cam, n_pt, n_obs = int(text[0]), int(text[1]), int(text[2])
    head = 3 + 4 * n_obs
    ob = torch.tensor([float(x) for x in text[3:head]], dtype=torch.float64).view(n_obs, 4)
    rest = torch.tensor([float(x) for x in text[head : head + 9 * n_cam + 3 * n_pt]], dtype=torch.float64)
    cam, pts = rest[: 9 * n_cam].view(n_cam, 9).clone(), rest[9 * n_cam :].view(n_pt, 3).clone()
    return (
        cam.to(device),
        pts.to(device),
        ob[:, 0].long().to(device),
        ob[:, 1].long().to(device),
        (-ob[:, 2:]).to(device),
    )
