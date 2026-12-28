"""Calibration from planar targets: Zhang initialisation and a sparse Levenberg-Marquardt over cameras and views.

Everything is float64 on the CPU: the systems are small (a few hundred parameters) and the CPU has no launch
latency. Models (the coefficient order of `stereo.geometry.camera`):

| model | coefficients | projection |
|---|---|---|
| `pinhole` | none | `u = fx x / z + cx` |
| `opencv` | `k1 k2 p1 p2 k3` | radial-tangential, as `cv2.projectPoints` |
| `kb4` | `k1 k2 k3 k4` | Kannala-Brandt fisheye, as `cv2.fisheye.projectPoints` |

A rig has camera 0 as its reference: the pose of camera `c` maps camera-0 coordinates to camera `c`, the pose of
view `v` maps board coordinates to camera 0. Jacobians are analytic (the tests compare them with finite
differences); rotations are updated on the left, `R <- exp(w) R`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.small_linalg import linalg

if TYPE_CHECKING:
    import torch
else:
    torch = lazy("torch")

COEFFICIENTS = {"pinhole": 0, "opencv": 5, "kb4": 4}
CAMERA_IDS = {"pinhole": "pinhole", "opencv": "pinhole-opencv", "kb4": "kb4"}
_SMALL = 1e-9


def skew(v: torch.Tensor) -> torch.Tensor:
    """`[..., 3]` -> `[..., 3, 3]` cross-product matrices."""
    z = torch.zeros_like(v[..., 0])
    x, y, w = v.unbind(-1)
    return torch.stack((z, -w, y, w, z, -x, -y, x, z), -1).reshape(*v.shape, 3)


def rodrigues(w: torch.Tensor) -> torch.Tensor:
    """Rotation matrices `[..., 3, 3]` of axis-angle vectors `[..., 3]`."""
    theta = w.norm(dim=-1, keepdim=True).unsqueeze(-1)
    k = skew(w)
    small = theta < _SMALL
    s = torch.where(small, torch.ones_like(theta), torch.sin(theta) / theta.clamp_min(_SMALL))
    c = torch.where(small, 0.5 * torch.ones_like(theta), (1 - torch.cos(theta)) / theta.clamp_min(_SMALL) ** 2)
    return torch.eye(3, dtype=w.dtype) + s * k + c * (k @ k)


def project(model: str, intr: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pixels `[..., 2]` of camera points `p [..., 3]` and the Jacobians wrt `intr [..., K]` and `p`.

    `intr` is `fx fy cx cy coefficients...`, broadcast against `p`'s leading dimensions. Returns `(uv, d uv / d
    intr [..., 2, K], d uv / d p [..., 2, 3])`.
    """
    fx, fy, cx, cy = intr[..., 0], intr[..., 1], intr[..., 2], intr[..., 3]
    x, y, z = p.unbind(-1)
    if model == "kb4":
        xd, yd, dn, dk = _kb4(intr[..., 4:], x, y, z)
    else:
        zi = 1 / z
        mx, my = x * zi, y * zi
        dn_dp = torch.stack((zi, torch.zeros_like(zi), -mx * zi, torch.zeros_like(zi), zi, -my * zi), -1).reshape(
            *x.shape, 2, 3
        )
        if model == "pinhole":
            xd, yd, dd, dk = mx, my, None, None
        else:
            xd, yd, dd, dk = _radtan(intr[..., 4:], mx, my)
        dn = dn_dp if dd is None else dd @ dn_dp
    uv = torch.stack((fx * xd + cx, fy * yd + cy), -1)
    zero, one = torch.zeros_like(xd), torch.ones_like(xd)
    d_intr = torch.stack((xd, zero, one, zero, zero, yd, zero, one), -1).reshape(*xd.shape, 2, 4)
    if dk is not None:
        f = torch.stack((fx, fy), -1).expand(*xd.shape, 2).unsqueeze(-1)
        d_intr = torch.cat((d_intr, f * dk), -1)
    scale = torch.stack((fx, fy), -1).expand(*xd.shape, 2).unsqueeze(-1)
    return uv, d_intr, scale * dn


def _radtan(
    k: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """OpenCV `k1 k2 p1 p2 k3` distortion of normalised points, `d / d(x, y)` and `d / d coefficients`."""
    k1, k2, p1, p2, k3 = k.unbind(-1)
    r2 = x * x + y * y
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    drad = k1 + r2 * (2 * k2 + 3 * k3 * r2)
    xy = x * y
    xd = x * rad + 2 * p1 * xy + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * xy
    j = torch.stack(
        (
            rad + 2 * x * x * drad + 2 * p1 * y + 6 * p2 * x,
            2 * xy * drad + 2 * p1 * x + 2 * p2 * y,
            2 * xy * drad + 2 * p1 * x + 2 * p2 * y,
            rad + 2 * y * y * drad + 6 * p1 * y + 2 * p2 * x,
        ),
        -1,
    ).reshape(*x.shape, 2, 2)
    r4 = r2 * r2
    dk = torch.stack(
        (x * r2, x * r4, 2 * xy, r2 + 2 * x * x, x * r4 * r2, y * r2, y * r4, r2 + 2 * y * y, 2 * xy, y * r4 * r2), -1
    ).reshape(*x.shape, 2, 5)
    return xd, yd, j, dk


def _kb4(
    k: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kannala-Brandt `theta_d / r * (x, y)` of camera points, `d / d p [..., 2, 3]` and `d / d k [..., 2, 4]`."""
    k1, k2, k3, k4 = k.unbind(-1)
    rho = torch.sqrt(x * x + y * y)
    th = torch.atan2(rho, z)
    t2 = th * th
    thd = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    dthd = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
    near = rho < _SMALL * z.abs().clamp_min(1)
    rs = rho.clamp_min(1e-300)
    s = torch.where(near, (1 + k1 * t2) / z, thd / rs)  # theta_d / rho; at the axis theta / rho -> 1 / z
    xd, yd = s * x, s * y
    n2 = rho * rho + z * z
    # d theta / d (x, y, z) = (x z / (rho n2), y z / (rho n2), -rho / n2); ds/drho = (dthd dtheta/drho - s) / rho
    ds_drho_over_rho = torch.where(near, torch.zeros_like(rho), (dthd * z / n2 - s) / (rs * rs))
    ds_dz = dthd * (-rho / n2) / rs
    ds_dz = torch.where(near, -1 / (z * z), ds_dz)
    j = torch.stack(
        (
            s + x * x * ds_drho_over_rho,
            x * y * ds_drho_over_rho,
            x * ds_dz,
            x * y * ds_drho_over_rho,
            s + y * y * ds_drho_over_rho,
            y * ds_dz,
        ),
        -1,
    ).reshape(*x.shape, 2, 3)
    powers = torch.stack((th * t2, th * t2**2, th * t2**3, th * t2**4), -1) / rs.unsqueeze(-1)
    powers = torch.where(near.unsqueeze(-1), torch.zeros_like(powers), powers)
    dk = torch.stack((x.unsqueeze(-1) * powers, y.unsqueeze(-1) * powers), -2)
    return xd, yd, j, dk


@dataclass
class Problem:
    """Observations of one planar target: `uv [O, N, 2]` pixels of the board points `obj [N, 3]`.

    Observation `o` is camera `cam[o]` looking at view (board pose) `view[o]`.
    """

    model: list[str]
    sizes: list[tuple[int, int]]  # (height, width) per camera
    obj: torch.Tensor
    uv: torch.Tensor
    cam: torch.Tensor
    view: torch.Tensor


@dataclass
class State:
    """Intrinsics `[C, 4 + K]` per camera, camera poses `[C, 3, 3] / [C, 3]` (camera 0: identity), views."""

    intr: list[torch.Tensor]
    cam_r: torch.Tensor
    cam_t: torch.Tensor
    view_r: torch.Tensor
    view_t: torch.Tensor


def residuals(prob: Problem, st: State, *, jacobian: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reprojection residuals `[O, N, 2]` (pixels) and the Jacobian `[O, N, 2, M]` over each observation's columns.

    Columns per observation: the camera's intrinsics (padded to the longest model), the camera pose (6, zero for
    camera 0) and the view pose (6).
    """
    q = prob.obj @ st.view_r[prob.view].transpose(1, 2) + st.view_t[prob.view, None]  # [O, N, 3] camera-0 frame
    rc, tc = st.cam_r[prob.cam], st.cam_t[prob.cam]
    rq = q @ rc.transpose(1, 2)
    p = rq + tc[:, None]
    width = max(4 + COEFFICIENTS[m] for m in prob.model)
    uv = torch.empty_like(prob.uv)
    d_intr = torch.zeros((*prob.uv.shape, width), dtype=torch.float64) if jacobian else None
    d_p = torch.empty((*prob.uv.shape, 3), dtype=torch.float64) if jacobian else None
    for c, model in enumerate(prob.model):
        sel = prob.cam == c
        if not bool(sel.any()):
            continue
        u, di, dp = project(model, st.intr[c], p[sel])
        uv[sel] = u
        if d_intr is not None and d_p is not None:
            d_intr[sel, ..., : di.shape[-1]] = di
            d_p[sel] = dp
    seen = torch.isfinite(prob.uv).all(-1, keepdim=True)  # NaN: a corner not seen in this view (ChArUco)
    r = torch.where(seen, uv - prob.uv, 0.0)
    if d_intr is None or d_p is None:
        return r, None
    d_cam = torch.cat((-d_p @ skew(rq), d_p), -1) * (prob.cam > 0).to(torch.float64)[:, None, None, None]
    dq = d_p @ rc[:, None]  # d uv / d q
    rx = prob.obj @ st.view_r[prob.view].transpose(1, 2)
    d_view = torch.cat((-dq @ skew(rx), dq), -1)
    return r, torch.cat((d_intr, d_cam, d_view), -1) * seen[..., None].to(torch.float64)


def _columns(prob: Problem, n_cams: int, width: int) -> tuple[torch.Tensor, int]:
    """Global parameter column of each observation column (`[O, M]`) and the parameter count (+1 dummy at the end)."""
    cam_base = n_cams * width
    view_base = cam_base + 6 * (n_cams - 1)
    n_views = int(prob.view.max()) + 1
    total = view_base + 6 * n_views
    six = torch.arange(6)
    intr = prob.cam[:, None] * width + torch.arange(width)
    cam = torch.where(prob.cam[:, None] > 0, cam_base + (prob.cam[:, None] - 1) * 6 + six, total)
    view = view_base + prob.view[:, None] * 6 + six
    return torch.cat((intr, cam, view), 1), total


def _apply(st: State, delta: torch.Tensor, width: int) -> State:
    n_cams = len(st.intr)
    intr = [st.intr[c] + delta[c * width : c * width + st.intr[c].numel()] for c in range(n_cams)]
    base = n_cams * width
    dc = delta[base : base + 6 * (n_cams - 1)].reshape(-1, 6)
    cam_r, cam_t = st.cam_r.clone(), st.cam_t.clone()
    if n_cams > 1:
        cam_r[1:] = rodrigues(dc[:, :3]) @ st.cam_r[1:]
        cam_t[1:] = st.cam_t[1:] + dc[:, 3:]
    dv = delta[base + 6 * (n_cams - 1) :].reshape(-1, 6)
    view_r = rodrigues(dv[:, :3]) @ st.view_r
    return State(intr, cam_r, cam_t, view_r, st.view_t + dv[:, 3:])


def _weights(r: torch.Tensor, huber: float) -> torch.Tensor:
    e = r.norm(dim=-1)
    return torch.where(e <= huber, torch.ones_like(e), huber / e.clamp_min(_SMALL))


def _cost(r: torch.Tensor, huber: float) -> float:
    e = r.norm(dim=-1)
    return float(torch.where(e <= huber, 0.5 * e * e, huber * (e - 0.5 * huber)).sum())


def refine(  # noqa: PLR0913 - the problem and the solver options
    prob: Problem,
    st: State,
    *,
    fixed: torch.Tensor | None = None,
    huber: float = 2.0,
    iterations: int = 100,
    tol: float = 1e-10,
) -> tuple[State, torch.Tensor]:
    """Levenberg-Marquardt on the robust (Huber, `huber` pixels) reprojection error; returns the state and `H`.

    `fixed` masks parameter columns (bool over the global columns) that stay put. `H` is the Gauss-Newton matrix
    at the solution (for the covariance).
    """
    n_cams = len(st.intr)
    width = max(4 + COEFFICIENTS[m] for m in prob.model)
    cols, total = _columns(prob, n_cams, width)
    keep = torch.ones(total + 1, dtype=torch.bool)
    keep[total] = False
    for c, m in enumerate(prob.model):  # padded intrinsics of shorter models
        keep[c * width + 4 + COEFFICIENTS[m] : (c + 1) * width] = False
    if fixed is not None:
        keep[:total] &= ~fixed
    idx = keep.nonzero().squeeze(1)
    r, jac = residuals(prob, st, jacobian=True)
    cost = _cost(r, huber)
    lam = 1e-3
    h = torch.zeros(0)
    for _ in range(iterations):
        assert jac is not None  # noqa: S101 - jacobian=True
        w = _weights(r, huber)[..., None, None]  # [O, N, 1, 1]
        o, m = jac.shape[0], jac.shape[-1]
        jw = (jac * w).reshape(o, -1, m).transpose(1, 2)  # [O, M, 2N]
        jtj = torch.bmm(jw, jac.reshape(o, -1, m))  # [O, M, M]
        jtr = torch.bmm(jw, r.reshape(o, -1, 1))[..., 0]
        h = torch.zeros(total + 1, total + 1, dtype=torch.float64)
        h.index_put_((cols[:, :, None].expand_as(jtj), cols[:, None, :].expand_as(jtj)), jtj, accumulate=True)
        g = torch.zeros(total + 1, dtype=torch.float64).index_put_((cols,), jtr, accumulate=True)
        hs, gs = h[idx][:, idx], g[idx]
        diag = hs.diagonal().clamp_min(1e-12)
        improved = False
        for _ in range(10):
            a = hs + lam * torch.diag(diag)
            step = linalg.solve(a, -gs)  # LU, not Cholesky: a nearly singular view stays finite
            if float(-(gs @ step) - 0.5 * (step @ (hs @ step))) <= tol * max(cost, 1e-12):
                break  # the Gauss-Newton model predicts no gain: converged, `h` is at the solution
            delta = torch.zeros(total + 1, dtype=torch.float64)
            delta[idx] = step
            trial = _apply(st, delta[:total], width)
            rt, jt = residuals(prob, trial, jacobian=True)
            ct = _cost(rt, huber)
            if math.isfinite(ct) and ct < cost:
                st, r, jac, lam = trial, rt, jt, max(lam / 3, 1e-9)
                improved = cost - ct > tol * max(cost, 1e-12)
                cost = ct
                break
            lam *= 4
        if not improved:
            break
    return st, h[:total, :total]


def homographies(obj: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """DLT homographies `[O, 3, 3]` from board points `obj [N, 2]` to `uv [O, N, 2]` (normalised, SVD).

    NaN points are left out.
    """
    seen = torch.isfinite(uv).all(-1).to(torch.float64)  # [O, N]
    count = seen.sum(-1).clamp_min(1)[:, None, None]

    def norm(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = torch.where(seen[..., None] > 0, p, 0.0)
        mean = (p * seen[..., None]).sum(-2, keepdim=True) / count
        s = math.sqrt(2) / ((p - mean).norm(dim=-1) * seen).sum(-1).div(count[:, 0, 0]).clamp_min(_SMALL)
        t = torch.zeros((*p.shape[:-2], 3, 3), dtype=torch.float64)
        t[..., 0, 0] = t[..., 1, 1] = s
        t[..., :2, 2] = -s[..., None] * mean[..., 0, :]
        t[..., 2, 2] = 1
        return (p - mean) * s[..., None, None], t

    a, ta = norm(obj.expand(uv.shape[0], -1, -1))
    b, tb = norm(uv)
    x, y = a[..., 0], a[..., 1]
    u, v = b[..., 0], b[..., 1]
    one, zero = seen, torch.zeros_like(x)
    r1 = torch.stack((-x, -y, -one, zero, zero, zero, u * x, u * y, u), -1) * seen[..., None]
    r2 = torch.stack((zero, zero, zero, -x, -y, -one, v * x, v * y, v), -1) * seen[..., None]
    m = torch.cat((r1, r2), 1)
    hn = linalg.svd(m, full_matrices=False).Vh[:, -1].reshape(-1, 3, 3)
    return linalg.inv(tb) @ hn @ ta


def zhang(hom: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Zero-skew Zhang intrinsics `fx fy cx cy` from homographies; principal point at the centre if ill-posed."""
    h, w = size
    hn = hom / hom[:, 2:, 2:].abs().clamp_min(_SMALL)

    def vij(i: int, j: int) -> torch.Tensor:  # b = (B11, B22, B13, B23, B33) with B12 = 0
        hi, hj = hn[:, :, i], hn[:, :, j]
        return torch.stack(
            (hi[:, 0] * hj[:, 0], hi[:, 1] * hj[:, 1], hi[:, 2] * hj[:, 0] + hi[:, 0] * hj[:, 2],
             hi[:, 2] * hj[:, 1] + hi[:, 1] * hj[:, 2], hi[:, 2] * hj[:, 2]), -1
        )  # fmt: skip

    if hom.shape[0] >= 3:  # noqa: PLR2004 - the principal point needs three views in general position
        v = torch.cat((vij(0, 1), vij(0, 0) - vij(1, 1)))
        b = linalg.svd(v / v.norm(dim=-1, keepdim=True).clamp_min(_SMALL), full_matrices=False).Vh[-1]
        b = b * torch.sign(b[0])
        b11, b22, b13, b23, b33 = b.tolist()
        if b11 > 0 and b22 > 0:
            cy = -b23 / b22
            cx = -b13 / b11
            lam = b33 - b13 * b13 / b11 - b23 * b23 / b22
            if lam > 0:
                fx, fy = math.sqrt(lam / b11), math.sqrt(lam / b22)
                if 0 <= cx <= w and 0 <= cy <= h and 0.1 * max(h, w) < fx < 20 * max(h, w):
                    return torch.tensor([fx, fy, cx, cy], dtype=torch.float64)
    return centred_focal(hom, size)


def centred_focal(hom: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """One focal length from the orthogonality of the homographies with the principal point at the image centre."""
    h, w = size
    shift = torch.tensor([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]], dtype=torch.float64)
    hn = shift @ hom
    h1, h2 = hn[:, :, 0], hn[:, :, 1]
    # h1^T diag(a, a, 1) h2 = 0 and h1^T W h1 = h2^T W h2 with a = 1 / f^2: least squares in a
    a1, b1 = h1[:, 0] * h2[:, 0] + h1[:, 1] * h2[:, 1], h1[:, 2] * h2[:, 2]
    a2, b2 = h1[:, 0] ** 2 + h1[:, 1] ** 2 - h2[:, 0] ** 2 - h2[:, 1] ** 2, h1[:, 2] ** 2 - h2[:, 2] ** 2
    a, b = torch.cat((a1, a2)), torch.cat((b1, b2))
    inv_f2 = float(-(a * b).sum() / (a * a).sum().clamp_min(_SMALL))
    f = 1 / math.sqrt(inv_f2) if inv_f2 > 0 else 0.8 * max(h, w)
    f = min(max(f, 0.1 * max(h, w)), 20 * max(h, w))
    return torch.tensor([f, f, w / 2, h / 2], dtype=torch.float64)


def poses(hom: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Board poses `R [O, 3, 3], t [O, 3]` from homographies in pixels and the camera matrix `[3, 3]`."""
    m = linalg.inv(k) @ hom
    scale = 2 / (m[:, :, 0].norm(dim=-1) + m[:, :, 1].norm(dim=-1))
    m = m * scale[:, None, None]
    m = m * torch.where(m[:, 2, 2] < 0, -1.0, 1.0).to(torch.float64)[:, None, None]  # board in front of the camera
    r = torch.stack((m[:, :, 0], m[:, :, 1], torch.linalg.cross(m[:, :, 0], m[:, :, 1])), -1)
    u, _, vh = linalg.svd(r)
    d = linalg.det(u @ vh)
    u = torch.cat((u[:, :, :2], u[:, :, 2:] * d[:, None, None]), -1)
    return u @ vh, m[:, :, 2]


def lift_equidistant(uv: torch.Tensor, intr: torch.Tensor) -> torch.Tensor:
    """Pinhole-normalised points of pixels under the equidistant fisheye (`theta = r / f`), clamped below 85 deg."""
    mx, my = (uv[..., 0] - intr[2]) / intr[0], (uv[..., 1] - intr[3]) / intr[1]
    th = torch.sqrt(mx * mx + my * my).clamp(max=math.radians(85))
    r = torch.sqrt(mx * mx + my * my).clamp_min(_SMALL)
    s = torch.tan(th) / r
    return torch.stack((mx * s, my * s), -1)


def init_camera(model: str, obj: torch.Tensor, uv: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Initial intrinsics (`fx fy cx cy` + zero coefficients) from the views `uv [O, N, 2]` of one camera."""
    if model != "kb4":
        k4 = zhang(homographies(obj[:, :2], uv), size)
    else:  # equidistant lift with the focal length of the best rotation consistency (all candidates in one batch)
        h, w = size
        focal = torch.from_numpy(np.geomspace(0.15, 3.0, 40) * max(h, w))
        cands = torch.stack((focal, focal, torch.full_like(focal, w / 2), torch.full_like(focal, h / 2)), -1)
        lifted = torch.cat([lift_equidistant(uv, c) for c in cands])
        hn = homographies(obj[:, :2], lifted).view(len(cands), uv.shape[0], 3, 3)
        n1, n2 = hn[..., 0].norm(dim=-1), hn[..., 1].norm(dim=-1)
        err = ((hn[..., 0] * hn[..., 1]).sum(-1) ** 2 / (n1 * n2) ** 2).mean(-1) + (
            (n1 - n2) / (n1 + n2)
        ).square().mean(-1)
        k4 = cands[int(err.nan_to_num(math.inf).argmin())]
    return torch.cat((k4, torch.zeros(COEFFICIENTS[model], dtype=torch.float64)))


def view_poses(model: str, intr: torch.Tensor, obj: torch.Tensor, uv: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Board poses of the views `uv [O, N, 2]` of one camera from its (initial) intrinsics."""
    k = torch.tensor([[intr[0], 0, intr[2]], [0, intr[1], intr[3]], [0, 0, 1]], dtype=torch.float64)
    if model == "kb4":
        return poses(homographies(obj[:, :2], lift_equidistant(uv, intr)), torch.eye(3, dtype=torch.float64))
    return poses(homographies(obj[:, :2], uv), k)


def mean_rotation(r: torch.Tensor) -> torch.Tensor:
    """Chordal L2 mean of rotations `[N, 3, 3]`."""
    u, _, vh = linalg.svd(r.sum(0))
    d = linalg.det(u @ vh)
    return u @ torch.diag(torch.tensor([1.0, 1.0, float(d)], dtype=torch.float64)) @ vh


def check_sizes(model: str) -> int:
    """The coefficient count of `model`, or `InputError`."""
    if model not in COEFFICIENTS:
        msg = f"model must be one of {', '.join(COEFFICIENTS)}, got {model!r}"
        raise InputError(msg)
    return COEFFICIENTS[model]
