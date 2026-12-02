"""The per-pixel work of `host._Fit` (residuals, costs, Jacobians, normal equations) on the GPU (MLX, float32).

The 3x3 solves, the manifold update and the damping stay on the host; only the cost and the normal equations cross.
"""

from __future__ import annotations

import numpy as np

from fastforks._core.mlx import mx

from .host import F32, LOSS_SCALE, _Fit, _j_plus


def _unit(x: mx.array) -> mx.array:
    return x / mx.maximum(mx.sqrt(mx.sum(x * x, -1, keepdims=True)), 1e-12)


def _huber(r2: mx.array, conf: mx.array) -> tuple[mx.array, mx.array]:
    a2 = LOSS_SCALE**2
    x = r2 / a2
    mask = x <= 1
    sx = mx.sqrt(x + 1e-8)
    isx = mx.maximum(1 / sx, float(np.finfo(F32).eps))
    loss = mx.where(mask, x, 2 * sx - 1) * a2
    return loss * conf, mx.where(mask, 1.0, isx) * conf


class GpuFit(_Fit):
    """`_Fit` with `terms` evaluated by MLX."""

    def __init__(self, data: dict[str, np.ndarray], scales: np.ndarray) -> None:
        """Upload the fixed fields once."""
        super().__init__(data, scales)
        self._xy, self._up, self._sin_lat = mx.array(self.xy), mx.array(self.up), mx.array(self.sin_lat)
        self._up_conf, self._lat_conf = mx.array(self.up_conf), mx.array(self.lat_conf)

    def terms(self):  # noqa: ANN201 - the base class's signature
        """The cost `[B]` and the (already computed) normal equations of the current estimate."""
        g, f, c = mx.array(self.g), mx.array(self.f), mx.array(self.c)
        dg = mx.array(_j_plus(self.g))  # [B, 3, 2]
        uv = (self._xy[None] - c) / f[:, None, :]  # [B, N, 2]
        u0, u1 = uv[..., 0], uv[..., 1]
        gg = g[:, None, :]
        up = _unit(gg[..., :2] - gg[..., 2:] * uv)
        rays = _unit(mx.concatenate([uv, mx.ones_like(uv[..., :1])], -1))
        lat = mx.clip(mx.sum(rays * gg, -1), -1 + 1e-6, 1 - 1e-6)
        r_up, r_lat = self._up - up, self._sin_lat - lat
        up_cost, up_w = _huber(mx.sum(r_up * r_up, -1), self._up_conf)
        lat_cost, lat_w = _huber(r_lat * r_lat, self._lat_conf)
        cost = mx.mean(up_cost, -1) + mx.mean(lat_cost, -1)
        # Jacobians in (gravity (2), log focal)
        c2 = g[:, 2][:, None]
        p0, p1 = g[:, None, 0] - c2 * u0, g[:, None, 1] - c2 * u1
        norm = mx.sqrt(p0 * p0 + p1 * p1)
        norm = mx.where(mx.any(norm == 0), norm + 1e-6, norm)  # upstream's guard acts on the whole batch
        a, k = 1 / norm, 1 / norm**3
        n00, n01, n11 = a - p0 * p0 * k, -p0 * p1 * k, a - p1 * p1 * k
        d = [dg[:, None, i, :] for i in range(3)]  # [B, 1, 2]
        row0 = mx.concatenate([d[0] - u0[..., None] * d[2], (c2 * u0)[..., None]], -1)  # [B, N, 3]
        row1 = mx.concatenate([d[1] - u1[..., None] * d[2], (c2 * u1)[..., None]], -1)
        j_up = mx.stack(
            [n00[..., None] * row0 + n01[..., None] * row1, n01[..., None] * row0 + n11[..., None] * row1], 2
        )
        m2 = u0 * u0 + u1 * u1 + 1
        m = mx.sqrt(m2)
        r0, r1, r2 = u0 / m, u1 / m, 1 / m
        j_lat_g = r0[..., None] * d[0] + r1[..., None] * d[1] + r2[..., None] * d[2]
        gu = g[:, None, 0] * r0 + g[:, None, 1] * r1 + g[:, None, 2] * r2
        j_lat_f = -(g[:, None, 0] * u0 + g[:, None, 1] * u1) / m + gu * (m2 - 1) / m**2
        j_lat = mx.concatenate([j_lat_g, j_lat_f[..., None]], -1)  # [B, N, 3]
        b = self.b
        ju = j_up.reshape(b, -1, 3)  # [B, 2N, 3]
        wu = mx.repeat(up_w, 2, axis=1)[..., None]
        ru = r_up.reshape(b, -1, 1)
        wl = lat_w[..., None]
        ju_t, jl_t = mx.transpose(ju, (0, 2, 1)), mx.transpose(j_lat, (0, 2, 1))
        hess = mx.matmul(ju_t, ju * wu) + mx.matmul(jl_t, j_lat * wl)
        grad = (mx.matmul(ju_t, ru * wu) + mx.matmul(jl_t, r_lat[..., None] * wl))[..., 0]
        mx.eval(cost, hess, grad)
        h_np, g_np = np.array(hess, np.float64), np.array(grad, np.float64)
        return np.array(cost), lambda: (h_np, g_np)
