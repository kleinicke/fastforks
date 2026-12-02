"""`host._residual_jac` on the GPU (MLX, float32): the same equations, the pinhole Gauss-Newton's per-pixel work.

The normal equations stay on the host in float64 (`host._step`); only the residuals and the Jacobian cross over.
"""

from __future__ import annotations

import numpy as np

from fastforks._core.mlx import mx

from .host import EPS, EPS_PARALLEL


def _dot3(a: mx.array, b: mx.array) -> mx.array:
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _normalize(x: mx.array) -> mx.array:
    return x / mx.maximum(mx.sqrt(_dot3(x, x))[..., None], 1e-12)


def _graph(params: mx.array, rays: mx.array, coords: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    one = mx.array(1.0)
    zero = mx.array(0.0)
    fxy, cxy = params[:, None, :2], params[:, None, 2:]
    x = _normalize(mx.concatenate([(coords - cxy) / fxy, mx.ones((*rays.shape[:2], 1))], -1))
    y = rays
    pole = mx.abs(x[..., 1]) >= 1 - EPS
    ctcp = mx.where(pole, one, x[..., 2])
    stcp = mx.where(pole, zero, x[..., 0])
    par = _normalize(mx.stack([ctcp, mx.zeros_like(ctcp), -stcp], -1))
    mer = mx.stack(
        [
            x[..., 1] * par[..., 2] - x[..., 2] * par[..., 1],
            x[..., 2] * par[..., 0] - x[..., 0] * par[..., 2],
            x[..., 0] * par[..., 1] - x[..., 1] * par[..., 0],
        ],
        -1,
    )
    cos = _dot3(x, y)
    not_par = cos < 1 - EPS_PARALLEL
    d = x - y
    dist = 2 * mx.arcsin(mx.clip(0.5 * mx.sqrt(_dot3(d, d)), 0, 1 - EPS))
    theta = mx.where(not_par, dist, one)
    scaled = mx.where(not_par[..., None], (theta / mx.sin(theta))[..., None] * y, y)
    res = mx.stack([_dot3(par, scaled), _dot3(mer, scaled)], -1)
    by = mx.stack([_dot3(par, y), _dot3(mer, y)], -1)[..., None]  # [B, N, 2, 1]
    cosg = mx.where(not_par, cos, zero)
    cosec2 = 1 / (1 - cosg * cosg)
    theta_cosec = dist * mx.sqrt(cosec2)
    t1 = mx.where(not_par, cosec2 * (1 - cosg * theta_cosec), mx.array(1 / 3))
    term1 = t1[..., None, None] * by * (x - y)[..., None, :]
    x0, x1, x2 = x[..., 0], x[..., 1], x[..., 2]
    y0, y1, y2 = y[..., 0], y[..., 1], y[..., 2]
    inorm = 1 / mx.maximum(mer[..., 1] ** 3, EPS)
    valid = inorm < 1 / EPS
    xy = x0 * y0 + x2 * y2
    x012 = x0 * x1 * x2
    row0 = mx.stack([-x2 * xy * inorm, mx.zeros_like(xy), x0 * xy * inorm], -1)
    row1 = mx.stack(
        [
            (x0**3 * y1 + x012 * y2 + x0 * x2**2 * y1 - x1 * x2**2 * y0) * inorm,
            -xy / mx.maximum(mer[..., 1], EPS),
            (-(x0**2) * x1 * y2 + x0**2 * x2 * y1 + x012 * y0 + x2**3 * y1) * inorm,
        ],
        -1,
    )
    term2 = mx.stack([row0, row1], -2)
    term2 = mx.where(not_par[..., None, None], theta_cosec[..., None, None] * term2, term2)
    dlog = term1 + term2  # [B, N, 2, 3]
    xp = x / mx.maximum(x[..., 2:], EPS)
    proj = xp[..., :2]
    xin = (1 / mx.sqrt(_dot3(xp, xp)))[..., None, None]
    s = _dot3(dlog, xp[..., None, :])[..., None]  # [B, N, 2, 1]
    q = xin * (dlog[..., :2] - xin**2 * s * proj[..., None, :])
    inf = -1 / fxy
    pinf = proj * inf
    jac = mx.stack(
        [
            q[..., 0] * pinf[..., None, 0],
            q[..., 1] * pinf[..., None, 1],
            q[..., 0] * inf[..., None, 0],
            q[..., 1] * inf[..., None, 1],
        ],
        -1,
    )
    return res, jac, valid


def residual_jac(params: np.ndarray, rays: np.ndarray, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop-in for `host._residual_jac`: residuals `[B, N, 2]`, Jacobian `[B, N, 2, 4]`, valid `[B, N]` (NumPy)."""
    out = _graph(mx.array(params), mx.array(rays), mx.array(coords))
    mx.eval(*out)
    return tuple(np.array(o) for o in out)  # ty: ignore[invalid-return-type]
