"""GeoCalib's host steps on NumPy: pre-processing, the Levenberg-Marquardt camera fit, the camera of the input image.

The same equations as `model.preprocess` and `net.lm_optimizer.LMOptimizer` for the `pinhole` camera model (the only
model of the card; one focal length and the gravity direction are fitted, upstream's defaults: spherical gravity
manifold, log focal length, adaptive damping, early stop), without PyTorch.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.shared.torch_cpu_np import linear_taps

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .params import Params

F32 = np.float32
STEPS = 30  # `LMOptimizer.num_steps`
LAMBDA = 0.1  # initial damping
LAMBDA_RANGE = (1e-6, 1e2)
TOL = 1e-8  # early stop: `allclose` atol and rtol of the costs
LOSS_SCALE = 1e-2  # `up_loss_fn_scale` and `lat_loss_fn_scale`
FOCAL_FOV = (150.0, 5.0)  # the focal length stays between these vertical fields of view (degrees)
INIT_FOCAL = 0.7  # initial focal length, times the longer side of the fields
EPS_ROLL = 1e-4  # `Gravity.eps`
TINY = 1e-7  # the manifold's small-vector threshold
UP_DIMS = 2  # the up field's components


def _gauss(sigma: float) -> np.ndarray:
    """The 1-D Gaussian of kornia's `resize(antialias=True)`: odd size `max(4 sigma, 3)`, normalised."""
    k = int(max(4.0 * sigma, 3))
    k += 1 - k % 2
    x = np.arange(k, dtype=F32) - k // 2
    g = np.exp(-(x**2) / (2.0 * np.float32(sigma) ** 2))
    return (g / g.sum()).astype(F32)


@functools.lru_cache(maxsize=16)
def resize_taps(n: int, target: int) -> tuple[np.ndarray, np.ndarray]:
    """One axis of the resize: kornia's antialiasing blur (reflect borders, only when shrinking), then bilinear.

    Returns:
        `(columns, weights)`, both `[target, K]`: output `i` is the sum of `weights[i] * x[columns[i]]`.
    """
    (i0, i1), (w0, w1) = linear_taps(n, target)
    factor = n / target
    g = _gauss(max((factor - 1.0) / 2.0, 0.001)) if factor > 1 and n > 1 else np.ones(1, F32)
    r = len(g) // 2
    k = min(len(g) + 1, n)
    first = np.clip(i0 - r, 0, n - k)[:, None]  # the reflected taps fall into the same window
    weights = np.zeros((target, k), F32)
    rows = np.arange(target)[:, None]
    period = max(2 * (n - 1), 1)
    for i, w in ((i0, w0), (i1, w1)):
        at = np.abs(i[:, None] + np.arange(-r, r + 1)) % period
        np.add.at(weights, (rows, np.minimum(at, period - at) - first), np.asarray(w, F32)[:, None] * g)
    return first + np.arange(k), weights


def _axis(n: int, target: int) -> np.ndarray:
    """`resize_taps` as a `[target, n]` matrix."""
    m = np.zeros((target, n), F32)
    columns, weights = resize_taps(n, target)
    np.put_along_axis(m, columns, weights, 1)
    return m


def preprocess(image: np.ndarray, side: int, edge: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upstream `ImagePreprocessor({"resize": side, "edge_divisible_by": edge})` on `[B, 3, H, W]`.

    Returns:
        `(network input, scales [2] (x, y), crop_pad [2] (x, y, <= 0))`.
    """
    h, w = image.shape[-2:]
    aspect = w / h
    nh, nw = (side, int(side * aspect)) if aspect >= 1 else (int(side / aspect), side)
    x = np.matmul(np.matmul(_axis(h, nh), image.astype(F32)), _axis(w, nw).T)
    pw, ph = (nw // edge) * edge - nw, (nh // edge) * edge - nh  # fit_to_multiple(crop=True): pads <= 0
    left, top = pw // 2, ph // 2
    x = x[..., -top : nh + ph - top, -left : nw + pw - left]
    return np.ascontiguousarray(x), np.array([nw / w, nh / h], F32), np.array([pw, ph], F32)


def _unit(x: np.ndarray) -> np.ndarray:
    """`F.normalize(x, dim=-1)`."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _householder(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`SphericalManifold.householder_vector` of `[B, 3]`: the vector `v` and `beta`."""
    sigma = np.sum(x[..., :-1] ** 2, -1)
    pivot = x[..., -1]
    norm = np.linalg.norm(x, axis=-1)
    sigma = np.where(sigma < TINY, sigma + TINY, sigma)
    vpiv = np.where(pivot < 0, pivot - norm, -sigma / (pivot + norm))
    beta = 2 * vpiv**2 / (sigma + vpiv**2)
    v = np.concatenate([x[..., :-1] / vpiv[..., None], np.ones_like(vpiv)[..., None]], -1)
    return v, beta


def _j_plus(x: np.ndarray) -> np.ndarray:
    """`SphericalManifold.J_plus`: `[B, 3, 2]`."""
    v, beta = _householder(x)
    h = np.eye(3, dtype=x.dtype) - beta[:, None, None] * v[:, :, None] * v[:, None, :]
    return h[..., :-1]


def _plus(x: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """`SphericalManifold.plus`: `x` moved by the tangent vector `delta` (`[B, 2]`)."""
    nx = np.linalg.norm(x, axis=-1, keepdims=True)
    nd = np.linalg.norm(delta, axis=-1, keepdims=True)
    small = nd < TINY
    nd_ = np.where(small, nd + TINY, nd)
    sinc = np.where(small, np.ones_like(nd), np.sin(nd_) / nd_)
    y = np.concatenate([sinc * delta, np.cos(nd)], -1)
    v, beta = _householder(x)
    return nx * (y - v * (beta * np.sum(v * y, -1))[..., None])


class _Fit:
    """One LM fit: the fields, the pixel grid and the pinhole camera `(fx, fy, cx, cy)` with the gravity vector."""

    def __init__(self, data: dict[str, np.ndarray], scales: np.ndarray) -> None:
        up = data["up_field"]
        b, _, h, w = up.shape
        self.b, self.h, self.w = b, h, w
        ys, xs = np.mgrid[0:h, 0:w].astype(F32)
        self.xy = np.stack([xs.reshape(-1), ys.reshape(-1)], -1)  # [N, 2]
        self.up = up.transpose(0, 2, 3, 1).reshape(b, -1, 2)
        self.up_conf = data["up_confidence"].reshape(b, -1)
        self.sin_lat = np.sin(data["latitude_field"]).reshape(b, -1)
        self.lat_conf = data["latitude_confidence"].reshape(b, -1)
        f = np.full(b, INIT_FOCAL * max(h, w), F32)
        self.ratio = float(scales[0] / scales[1])  # fx / fy (kept through the fit)
        self.f = np.stack([f * self.ratio, f], -1)  # [B, 2]
        self.c = np.array([w / 2, h / 2], F32)
        self.g = np.tile(np.array([0.0, -1.0, 0.0], F32), (b, 1))  # roll = pitch = 0
        lo = h / 2 / np.tan(np.radians(FOCAL_FOV[0]) / 2)
        hi = h / 2 / np.tan(np.radians(FOCAL_FOV[1]) / 2)
        self.limits = (F32(lo), F32(hi))

    def _uv(self) -> np.ndarray:
        return (self.xy[None] - self.c) / self.f[:, None, :]  # [B, N, 2]

    def residuals(self) -> tuple[np.ndarray, np.ndarray]:
        """`(up, latitude)` residuals `[B, N, 2]` and `[B, N]` of the current estimate."""
        uv = self._uv()
        g = self.g[:, None, :]
        up = _unit(g[..., :2] - g[..., 2:] * uv)
        rays = _unit(np.concatenate([uv, np.ones_like(uv[..., :1])], -1))
        lat = np.clip(np.sum(rays * g, -1), -1 + 1e-6, 1 - 1e-6)
        return self.up - up, self.sin_lat - lat

    @staticmethod
    def _huber(r2: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Scaled Huber cost and weight of the squared residuals, times the confidence."""
        a2 = LOSS_SCALE**2
        x = r2 / a2
        mask = x <= 1
        sx = np.sqrt(x + 1e-8)
        isx = np.maximum(1 / sx, np.finfo(F32).eps)
        loss = np.where(mask, x, 2 * sx - 1) * a2
        d1 = np.where(mask, 1.0, isx).astype(F32)
        return loss.astype(F32) * conf, d1 * conf

    def costs(self, res: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """The total cost `[B]` and the weights of both fields."""
        up_cost, up_w = self._huber(np.sum(res[0] ** 2, -1), self.up_conf)
        lat_cost, lat_w = self._huber(res[1] ** 2, self.lat_conf)
        return up_cost.mean(-1) + lat_cost.mean(-1), (up_w, lat_w)

    def jacobians(self) -> tuple[np.ndarray, np.ndarray]:
        """Jacobians of both fields in `(gravity (2), log focal)`: `[B, N, 2, 3]` and `[B, N, 3]`."""
        uv = self._uv()
        u0, u1 = uv[..., 0], uv[..., 1]
        g = self.g
        dg = _j_plus(g)  # [B, 3, 2]
        c = g[:, 2][:, None]
        p0, p1 = g[:, None, 0] - c * u0, g[:, None, 1] - c * u1
        norm = np.sqrt(p0 * p0 + p1 * p1)
        norm = np.where((norm == 0).any(), norm + 1e-6, norm)  # upstream's guard acts on the whole batch
        a, k = 1 / norm, 1 / norm**3
        n00, n01, n11 = a - p0 * p0 * k, -p0 * p1 * k, a - p1 * p1 * k  # Jacobian of `proj / |proj|`
        d = [dg[:, None, i, :] for i in range(3)]  # [B, 1, 2]
        row0 = np.concatenate([d[0] - u0[..., None] * d[2], (c * u0)[..., None]], -1)  # [B, N, 3]
        row1 = np.concatenate([d[1] - u1[..., None] * d[2], (c * u1)[..., None]], -1)
        j_up = np.stack(
            [n00[..., None] * row0 + n01[..., None] * row1, n01[..., None] * row0 + n11[..., None] * row1], 2
        )
        m2 = u0 * u0 + u1 * u1 + 1
        m = np.sqrt(m2)
        r0, r1, r2 = u0 / m, u1 / m, 1 / m
        j_lat_g = r0[..., None] * d[0] + r1[..., None] * d[1] + r2[..., None] * d[2]
        gu = g[:, None, 0] * r0 + g[:, None, 1] * r1 + g[:, None, 2] * r2
        j_lat_f = -(g[:, None, 0] * u0 + g[:, None, 1] * u1) / m + gu * (m2 - 1) / m**2
        return j_up, np.concatenate([j_lat_g, j_lat_f[..., None]], -1)

    def normal_equations(
        self, res: tuple[np.ndarray, np.ndarray], weights: tuple[np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The Gauss-Newton system `(hess [B, 3, 3], grad [B, 3])` of the current estimate (float64)."""
        j_up, j_lat = self.jacobians()
        b = self.b
        j = np.concatenate([j_up.reshape(b, -1, 3), j_lat], 1).astype(np.float64)  # [B, 3N, 3]
        r = np.concatenate([res[0].reshape(b, -1), res[1]], 1).astype(np.float64)
        w = np.concatenate([np.repeat(weights[0], 2, 1), weights[1]], 1).astype(np.float64)
        jw = j * w[..., None]
        grad = np.matmul(jw.transpose(0, 2, 1), r[..., None])[..., 0]
        return np.matmul(jw.transpose(0, 2, 1), j), grad

    def terms(self) -> tuple[np.ndarray, Callable[[], tuple[np.ndarray, np.ndarray]]]:
        """The cost `[B]` of the current estimate and, lazily, its Gauss-Newton system."""
        res = self.residuals()
        cost, weights = self.costs(res)
        return cost, lambda: self.normal_equations(res, weights)

    def step(self, hess: np.ndarray, grad: np.ndarray, lamb: np.ndarray) -> None:
        """One damped Gauss-Newton step on the camera and the gravity."""
        diag = np.diagonal(hess, axis1=-2, axis2=-1) * lamb[:, None]
        hess = hess + np.einsum("bi,ij->bij", np.maximum(diag, 1e-6), np.eye(3))
        try:
            delta = np.linalg.solve(hess, grad[..., None])[..., 0]
            np.linalg.cholesky(hess)  # a non-positive-definite system of any image gives no step at all
        except np.linalg.LinAlgError:
            delta = np.zeros_like(grad)
        delta = delta.astype(F32)
        self.g = _unit(_plus(self.g, delta[:, :2]))
        f = np.exp(np.log(self.f) + delta[:, 2:3])
        f = np.clip(f, *self.limits)
        self.f = np.stack([f[:, 1] * self.f[:, 0] / self.f[:, 1], f[:, 1]], -1)

    def run(self) -> None:
        """The LM loop of `LMOptimizer.optimize`."""
        cost, system = self.terms()
        lamb = np.full(self.b, LAMBDA, F32)
        for _ in range(STEPS):
            self.step(*system(), lamb)
            new_cost, system = self.terms()
            lamb = np.clip(lamb * np.where(new_cost > cost, 10.0, 0.1), *LAMBDA_RANGE).astype(F32)
            if np.allclose(new_cost, cost, rtol=TOL, atol=TOL):
                break
            cost = new_cost
        rows, columns = np.triu_indices(3)
        self.hess = system()[0][:, rows, columns]  # `[B, 6]`


def _angles(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`Gravity.roll` and `Gravity.pitch`."""
    roll = np.arcsin(-g[:, 0] / (np.sqrt(1 - g[:, 2] ** 2) + EPS_ROLL))
    roll = np.where(g[:, 1] < 0, roll, -roll - np.pi * np.sign(g[:, 0]))
    return roll.astype(F32), np.arcsin(g[:, 2]).astype(F32)


def uncertainties(hess: Any, tangent: Any, gravity: Any, sin_vfov: Any) -> dict[str, Any]:  # noqa: ANN401 - arrays
    """Standard deviations `[B]` in radians of roll, pitch and field of view from the end of the fit, NumPy or torch.

    `hess` `[B, 6]`: the upper triangle, row by row, of the normal matrix, whose inverse is the covariance of the two
    gravity parameters and the log focal length; `tangent` `[B, 3, 2]`: d `gravity` / d its parameters.
    """
    a, b, c, d, e, f = (hess[:, i] for i in range(6))
    cofactors = d * f - e * e, c * e - b * f, a * f - c * c
    det = a * cofactors[0] + b * cofactors[1] + c * (b * e - c * d)

    def sigma(p: Any, q: Any) -> Any:  # noqa: ANN401 - of the angle with these derivatives by the parameters
        return abs((cofactors[0] * p * p + 2 * cofactors[1] * p * q + cofactors[2] * q * q) / det) ** 0.5

    x, y = gravity[:, 0], gravity[:, 1]
    level2 = x * x + y * y  # cos(pitch)^2
    roll = (y[:, None] * tangent[:, 0] - x[:, None] * tangent[:, 1]) / level2[:, None]
    pitch = tangent[:, 2] / level2[:, None] ** 0.5
    log_focal = abs((a * d - b * b) / det) ** 0.5
    return {
        "roll_uncertainty": sigma(roll[:, 0], roll[:, 1]),
        "pitch_uncertainty": sigma(pitch[:, 0], pitch[:, 1]),
        "vfov_uncertainty": log_focal * sin_vfov,  # |d vfov / d log focal| = sin(vfov)
    }


def calibrate(
    image: np.ndarray,
    p: Params,
    fields: Callable[[np.ndarray], Sequence[np.ndarray]],
    fit_class: type[_Fit] = _Fit,
) -> dict[str, np.ndarray]:
    """Camera and gravity of `[B, 3, H, W]` RGB in `[0, 1]`; `fields(x)` is the network (four arrays of its fields)."""
    x, scales, crop = preprocess(image, p.resize, p.edge)
    names = ("up_field", "up_confidence", "latitude_field", "latitude_confidence")
    data = dict(zip(names, (np.asarray(a, F32) for a in fields(x)), strict=True))
    fit = fit_class(data, scales)
    fit.run()
    size = np.array([fit.w, fit.h], F32) - crop  # undo_scale_crop: the crop, then the scale
    c = (fit.c - crop / 2) / scales
    f = fit.f / scales
    k = np.zeros((fit.b, 3, 3), F32)
    k[:, 0, 0], k[:, 1, 1], k[:, 2, 2] = f[:, 0], f[:, 1], 1
    k[:, 0, 2], k[:, 1, 2] = c[0], c[1]
    roll, pitch = _angles(fit.g)
    vfov = 2 * np.arctan(size[1] / scales[1] / (2 * f[:, 1]))
    out = {"intrinsics": k, "gravity": fit.g, "roll": roll, "pitch": pitch, "vfov": vfov}
    out |= uncertainties(fit.hess, _j_plus(fit.g), fit.g, np.sin(vfov))
    return {name: v.astype(F32) for name, v in out.items()}
