"""AnyCalib's host steps in NumPy (no PyTorch): pre-processing, ray map, pinhole fit, camera of the input image.

The same equations as `model.py` / `net/` (`Pinhole.fit`, `GaussNewtonCalib`, `Unit3`), on the whole batch at once.
Reductions over the pixels run in float64; everything else is float32.
"""

from __future__ import annotations

from math import pi, tan
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from .params import Params

F32 = np.float32
EPS = float(np.finfo(F32).eps)
EPS_PARALLEL = 1e-4  # `Unit3.EPS_PARALLEL`
MAX_FOV = 170.0  # `Pinhole()`
SUPPORT = 2  # the bicubic kernel's radius


def _cubic_up(n_in: int, n_out: int, sf: float) -> np.ndarray:
    """`F.interpolate(mode="bicubic", scale_factor=sf, align_corners=False)` along one axis: `[n_out, n_in]`."""
    a = -0.75
    src = (np.arange(n_out) + 0.5) / sf - 0.5
    fl = np.floor(src)
    t = src - fl
    w0 = ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a
    w1 = ((a + 2) * t - (a + 3)) * t * t + 1
    u = 1 - t
    w2 = ((a + 2) * u - (a + 3)) * u * u + 1
    w3 = 1 - w0 - w1 - w2
    m = np.zeros((n_out, n_in))
    rows = np.arange(n_out)
    for k, wk in enumerate((w0, w1, w2, w3)):
        np.add.at(m, (rows, np.clip(fl.astype(int) - 1 + k, 0, n_in - 1)), wk)
    return m


def _cubic_aa(n_in: int, n_out: int) -> np.ndarray:
    """`F.interpolate(mode="bicubic", antialias=True)` along one axis: `[n_out, n_in]`."""
    a = -0.5
    scale = n_in / n_out
    support = 2 * scale if scale >= 1 else 2.0
    inv = 1 / scale if scale >= 1 else 1.0
    m = np.zeros((n_out, n_in))
    for i in range(n_out):
        c = scale * (i + 0.5)
        lo = max(int(c - support + 0.5), 0)
        hi = min(int(c + support + 0.5), n_in)
        x = np.abs((np.arange(lo, hi) - c + 0.5) * inv)
        w = np.where(
            x < 1, ((a + 2) * x - (a + 3)) * x * x + 1, np.where(x < SUPPORT, (((x - 5) * x + 8) * x - 4) * a, 0.0)
        )
        m[i, lo:hi] = w / w.sum()
    return m


def _apply(x: np.ndarray, mh: np.ndarray, mw: np.ndarray) -> np.ndarray:
    return np.matmul(np.matmul(mh.astype(F32), x), mw.T.astype(F32))


def preprocess(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upstream `AnyCalib.set_im_size` on `[B, 3, H, W]`: `(network input, scale_xy [2], shift_xy [2])`."""
    if tuple(image.shape[-2:]) == size:
        return image, np.ones(2, F32), np.zeros(2, F32)
    h, w = image.shape[-2:]
    ht, wt = size
    x = image
    s1 = (1.0, 1.0)
    if h < ht or w < wt:  # upsample (aspect ratio kept) until no side is shorter than the target
        sf = max(ht / h, wt / w)
        oh, ow = int(h * sf), int(w * sf)
        x = np.clip(_apply(x, _cubic_up(h, oh, sf), _cubic_up(w, ow, sf)), 0, 1)
        s1 = (ow / w, oh / h)
        h, w = oh, ow
    shift = [0.0, 0.0]
    ar = wt / ht
    if w / h > ar:  # crop the width
        c = round(w - h * ar)
        x = x[..., c // 2 : w - c + c // 2]
        shift[0] = -(c // 2)
    else:  # crop the height
        c = round(h - w / ar)
        x = x[..., c // 2 : h - c + c // 2, :]
        shift[1] = -(c // 2)
    h, w = x.shape[-2:]
    x = np.clip(_apply(x, _cubic_aa(h, ht), _cubic_aa(w, wt)), 0, 1)
    s2 = (wt / w, ht / h)
    scale = np.array([s1[0] * s2[0], s1[1] * s2[1]], F32)
    return x, scale, np.array([shift[0] * s2[0], shift[1] * s2[1]], F32)


def expmap_at_z1(v: np.ndarray) -> np.ndarray:
    """`Unit3.expmap_at_z1`: tangent coordinates `[..., 2]` -> unit vectors `[..., 3]`."""
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    small = theta <= EPS
    tg = np.where(small, F32(1), theta)
    scaled = np.where(small, v, np.sin(tg) * v / tg)
    return np.concatenate((scaled, np.cos(theta)), axis=-1).astype(F32)


def _dot3(a: np.ndarray, b: np.ndarray, *, keepdims: bool = False) -> np.ndarray:
    """`(a * b).sum(-1)` of 3-vectors without the slow reduction over a tiny axis."""
    d = a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]
    return d[..., None] if keepdims else d


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.sqrt(_dot3(x, x, keepdims=True)), 1e-12)


def _solve(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Batched `solve_ex`: `(solution [B, D], ok [B])`; a singular or non-finite system is not ok."""
    sol = np.full(b.shape, np.nan)
    ok = np.zeros(len(b), bool)
    for i in range(len(b)):
        try:
            sol[i] = np.linalg.solve(a[i], b[i])
            ok[i] = True
        except np.linalg.LinAlgError:
            pass
    return sol, ok


def _linear_fit(coords: np.ndarray, rays: np.ndarray) -> np.ndarray:
    """`Pinhole.fit` (no covariances, free principal point): `[B, 4]` float32, NaN where the system is singular."""
    proj = rays[..., :2] / np.maximum(rays[..., 2:], EPS)
    valid = np.linalg.norm(rays[..., :2], axis=-1) < rays[..., 2] * tan(0.5 * MAX_FOV * pi / 180)
    m = valid.astype(np.float64)
    nf = coords.max(0)  # [2]
    a0, a1 = (coords[:, 0] / nf[0]).astype(np.float64), (coords[:, 1] / nf[1]).astype(np.float64)
    bx, by = proj[..., 0].astype(np.float64), proj[..., 1].astype(np.float64)
    s = m.sum(-1)
    sa0, sa1 = m @ a0, m @ a1
    ata = np.zeros((len(rays), 4, 4))
    ata[:, 0, 0], ata[:, 1, 1] = m @ (a0 * a0), m @ (a1 * a1)
    ata[:, 0, 2] = ata[:, 2, 0] = -sa0
    ata[:, 1, 3] = ata[:, 3, 1] = -sa1
    ata[:, 2, 2] = ata[:, 3, 3] = s
    atb = np.stack(((m * bx) @ a0, (m * by) @ a1, -(m * bx).sum(-1), -(m * by).sum(-1)), -1)
    sol, ok = _solve(ata, atb)
    sol = np.nan_to_num(sol, nan=1.0, posinf=1.0, neginf=1.0)
    f = nf / sol[:, :2]
    out = np.concatenate((f, sol[:, 2:] * f), -1).astype(F32)
    ok &= np.isfinite(out).all(-1)
    return np.where(ok[:, None], out, F32(np.nan))


def _basis(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`Unit3.get_tangent_basis`: the parallel and meridian vectors `[..., 3]` at the unit vectors `x`."""
    pole = np.abs(x[..., 1]) >= 1 - EPS
    ctcp = np.where(pole, F32(1), x[..., 2])
    stcp = np.where(pole, F32(0), x[..., 0])
    par = _normalize(np.stack((ctcp, np.zeros_like(ctcp), -stcp), -1))
    mer = np.stack(
        (
            x[..., 1] * par[..., 2] - x[..., 2] * par[..., 1],
            x[..., 2] * par[..., 0] - x[..., 0] * par[..., 2],
            x[..., 0] * par[..., 1] - x[..., 1] * par[..., 0],
        ),
        -1,
    )
    return par, mer


def _distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    d = x - y
    chord = np.sqrt(_dot3(d, d))
    return 2 * np.arcsin(np.clip(0.5 * chord, 0, 1 - EPS))


def _residual_jac(
    params: np.ndarray, rays: np.ndarray, coords: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`res_and_jac_in_fitted_tangent` (pinhole): residuals `[B, N, 2]`, Jacobian `[B, N, 2, 4]`, valid `[B, N]`."""
    fxy, cxy = params[:, None, :2], params[:, None, 2:]
    x = _normalize(np.concatenate(((coords - cxy) / fxy, np.ones((*rays.shape[:2], 1), F32)), -1))  # best fit
    y = rays
    par, mer = _basis(x)
    cos = _dot3(x, y)
    not_par = cos < 1 - EPS_PARALLEL
    dist = _distance(x, y)
    theta = np.where(not_par, dist, F32(1))
    scaled = np.where(not_par[..., None], (theta / np.sin(theta))[..., None] * y, y)
    res = np.stack((_dot3(par, scaled), _dot3(mer, scaled)), -1)
    # dlog/dx
    basis = np.stack((par, mer), -2)  # [B, N, 2, 3]
    by = np.stack((_dot3(par, y), _dot3(mer, y)), -1)[..., None]  # [B, N, 2, 1]
    cosg = np.where(not_par, cos, F32(0))
    cosec2 = 1 / (1 - cosg * cosg)
    theta_cosec = dist * np.sqrt(cosec2)
    t1 = np.where(not_par, cosec2 * (1 - cosg * theta_cosec), F32(1 / 3))
    term1 = t1[..., None, None] * by * (x - y)[..., None, :]
    x0, x1, x2 = x[..., 0], x[..., 1], x[..., 2]
    y0, y1, y2 = y[..., 0], y[..., 1], y[..., 2]
    my = mer[..., 1]
    inorm = 1 / np.maximum(my**3, EPS)
    valid = inorm < 1 / EPS
    xy = x0 * y0 + x2 * y2
    x012 = x0 * x1 * x2
    term2 = np.zeros_like(basis)
    term2[..., 0, 0] = -x2 * xy * inorm
    term2[..., 0, 2] = x0 * xy * inorm
    term2[..., 1, 0] = (x0**3 * y1 + x012 * y2 + x0 * x2**2 * y1 - x1 * x2**2 * y0) * inorm
    term2[..., 1, 1] = -xy / np.maximum(my, EPS)
    term2[..., 1, 2] = (-(x0**2) * x1 * y2 + x0**2 * x2 * y1 + x012 * y0 + x2**3 * y1) * inorm
    term2 = np.where(not_par[..., None, None], theta_cosec[..., None, None] * term2, term2)
    dlog = term1 + term2  # [B, N, 2, 3]
    # dbearing/dparams
    xp = x / np.maximum(x[..., 2:], EPS)
    proj = xp[..., :2]
    xin = 1 / np.sqrt(_dot3(xp, xp))[..., None, None]  # [B, N, 1, 1]
    # q = dlog @ dbearing [B, N, 2, 2] with dbearing = xin (eye(3, 2) - xin^2 xp proj^T), without the 3x2 product
    s = _dot3(dlog, xp[..., None, :], keepdims=True)  # [B, N, 2, 1]
    q = xin * (dlog[..., :2] - xin**2 * s * proj[..., None, :])
    inf = -1 / fxy  # [B, 1, 2]
    # jac = q @ dfc: dfc has (proj * inf) on the diagonal columns 0-1 and inf on columns 2-3
    pinf = proj * inf  # [B, N, 2]
    jac = np.zeros((*rays.shape[:2], 2, 4), F32)
    jac[..., 0] = q[..., 0] * pinf[..., None, 0]
    jac[..., 1] = q[..., 1] * pinf[..., None, 1]
    jac[..., 2] = q[..., 0] * inf[..., None, 0]
    jac[..., 3] = q[..., 1] * inf[..., None, 1]
    return res, jac, valid


def _step(jac: np.ndarray, res: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """`solve_normal_eqs`: the Gauss-Newton step `[B, 4]` (0 for a singular system)."""
    wj = (jac * valid[..., None, None]).astype(np.float64)
    jtwj = np.einsum("bnri,bnrj->bij", wj, jac, dtype=np.float64, optimize=True)
    jtwr = np.einsum("bnri,bnr->bi", wj, -res.astype(np.float64), optimize=True)
    with np.errstate(all="ignore"):
        delta, ok = _solve(jtwj, jtwr)
    return np.where(ok[:, None], np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0), 0.0).astype(F32)


def _cost(res: np.ndarray, valid: np.ndarray) -> np.ndarray:
    c = (res.astype(np.float64) ** 2).sum(-1)
    return (c * valid).sum(-1) / valid.sum(-1)


def fit(
    rays: np.ndarray, h: int, w: int, iters: int, residual_jac: Callable[..., tuple[np.ndarray, ...]] = _residual_jac
) -> np.ndarray:
    """Pinhole `(fx, fy, cx, cy)` `[B, 4]` of rays `[B, h * w, 3]`: linear fit, Gauss-Newton steps (`model.fit`)."""
    xs, ys = np.meshgrid(np.arange(w, dtype=F32), np.arange(h, dtype=F32))
    coords = (np.stack((xs, ys), -1) + F32(0.5)).reshape(h * w, 2)
    init = _linear_fit(coords, rays)
    params = init
    with np.errstate(all="ignore"):
        res, jac, valid = residual_jac(params, rays, coords)
        cost0 = _cost(res, valid)
        for _ in range(iters):
            params = params + _step(jac, res, valid)
            res, jac, valid = residual_jac(params, rays, coords)
        cost = _cost(res, valid)
    return np.where((cost > cost0)[:, None], init, params).astype(F32)


def camera(params: np.ndarray, scale: np.ndarray, shift: np.ndarray, h: int) -> dict[str, np.ndarray]:
    """Intrinsics `[B, 3, 3]` and vertical field of view `[B]` of the input image (height `h`) from the fit."""
    params = np.concatenate((params[:, :2] / scale, (params[:, 2:] - shift) / scale), -1).astype(F32)
    b = len(params)
    k = np.zeros((b, 3, 3), F32)
    k[:, 0, 0], k[:, 1, 1], k[:, 0, 2], k[:, 1, 2], k[:, 2, 2] = *params.T, 1.0
    fy, cy = params[:, 1], params[:, 3]
    angles = 0.0
    for v in (np.zeros(b, F32), np.full(b, h, F32)):  # the rays through (cx, 0) and (cx, h)
        t = (v - cy) / fy
        angles = angles + np.arccos(np.clip(1 / np.sqrt(1 + t * t), -1, 1))
    return {"intrinsics": k, "vfov": np.asarray(angles, F32)}


def calibrate(
    image: np.ndarray,
    p: Params,
    tangent: Callable[[np.ndarray], np.ndarray],
    residual_jac: Callable[..., tuple[np.ndarray, ...]] = _residual_jac,
) -> dict[str, np.ndarray]:
    """Whole pipeline around `tangent`: network input `[B, 3, h, w]` -> tangent map `[B, h, w, 2]` (float32)."""
    from .params import target_size  # noqa: PLC0415

    h, w = image.shape[-2:]
    x, scale, shift = preprocess(image, target_size(h, w, p))
    rays = expmap_at_z1(tangent(x))
    b, hh, ww, _ = rays.shape
    return camera(fit(rays.reshape(b, hh * ww, 3), hh, ww, p.gn_iters, residual_jac), scale, shift, h)
