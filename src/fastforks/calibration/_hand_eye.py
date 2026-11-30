# ruff: noqa: PLR0913, PLR0917, PLR2004, TRY003, EM101, EM102 - solver arguments, numeric thresholds, short input errors
"""Hand-eye calibration: the camera-to-gripper (or camera-to-base) transform from robot poses and board poses.

```python
from fastforks import calibration

he = calibration.hand_eye(gripper_to_base, board_to_camera)  # eye-in-hand: camera on the gripper
he.matrix  # [4, 4] camera -> gripper;  he.board  # [4, 4] board -> base (the fixed board, also estimated)
he = calibration.hand_eye(gripper_to_base, board_to_camera, mode="eye_to_hand")  # camera fixed, board on the gripper
he.matrix  # camera -> base;  he.board  # board -> gripper
```

Every view `i` satisfies `G_i X B_i = Y`: `G` gripper -> base (robot kinematics), `B` board -> camera (a PnP pose),
`X` camera -> gripper, `Y` board -> base. Eye-to-hand uses the same equation with `G_i^-1`: `G_i^-1 X B_i = Y` with `X`
camera -> base and `Y` board -> gripper (OpenCV's convention as well: pass base -> gripper poses there).

Method: all view pairs give `A X = X B` (`A = G_j^-1 G_i`, `B = B_j B_i^-1`). The rotation of `X` is the Park
and Martin solution over all pairs, weighted by the rotation angle; the translation is the linear least-squares
solution. Then a joint Levenberg-Marquardt over `X` and `Y` (12 parameters) minimises either the pose residuals of all
views (rotation weighted by the board distance, so both parts are in metres), or, given the board's corners, the
pixel reprojection errors. The reprojection version weighs each view by what the corners can actually tell, and so
beats every pose-only method when the board poses are noisy (a far board, few pixels).

Float64 on the CPU: the systems are tiny and a launch costs more than the arithmetic.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr

if TYPE_CHECKING:
    import torch
else:
    torch = lazy("torch")

__all__ = ["HandEye", "hand_eye"]

_F64 = np.float64
_MODES = ("eye_in_hand", "eye_to_hand")
_ITERS = 30
_TOL = 1e-4  # stop when an iteration lowers the cost by less than this fraction
_EYE = np.eye(3)
_DIAG = np.arange(3)
_D6, _D12 = np.arange(6), np.arange(12)
_LOG_A, _LOG_B = [7, 2, 3], [5, 6, 1]


@dataclass(frozen=True)
class HandEye:
    """The result of `hand_eye`.

    Attributes:
        matrix: `[4, 4]` float64 `X`: camera -> gripper (`eye_in_hand`) or camera -> base (`eye_to_hand`).
        board: `[4, 4]` `Y`: board -> base (`eye_in_hand`) or board -> gripper (`eye_to_hand`), a by-product.
        rmse: `[]` residual after the refinement: pixels (joint fit, robot poses corrected) with `image_points`,
            else metres (translation; rotation scaled by the board distance).
        used: `[N]` bool: views the solution keeps (a view whose residual is far above the rest is left out).
        method: `"park"` (closed form only), `"pose"` or `"reprojection"` (what was refined).
    """

    matrix: torch.Tensor
    board: torch.Tensor
    rmse: torch.Tensor
    used: torch.Tensor
    method: str

    __repr__ = short_repr

    @property
    def R(self) -> torch.Tensor:  # noqa: N802 - the usual symbol
        """`[3, 3]` rotation of `matrix`."""
        return self.matrix[:3, :3]

    @property
    def t(self) -> torch.Tensor:
        """`[3]` translation of `matrix` (units of the input poses)."""
        return self.matrix[:3, 3]


def _poses(x: object, name: str) -> np.ndarray:
    t = np.asarray(torch.as_tensor(x).to(torch.float64).numpy())
    if t.shape == (4, 4):
        t = t[None]
    if t.ndim != 3 or t.shape[1:] != (4, 4):
        raise InputError(f"{name} must be [N, 4, 4] homogeneous poses; got {tuple(t.shape)}")
    if not np.isfinite(t).all():
        raise InputError(f"{name} contains NaN or Inf")
    return t


def _skew(v: np.ndarray) -> np.ndarray:
    """`[..., 3]` -> `[..., 3, 3]` cross-product matrices."""
    out = np.zeros((*v.shape, 3))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 0] = -v[..., 2], v[..., 1], v[..., 2]
    out[..., 1, 2], out[..., 2, 0], out[..., 2, 1] = -v[..., 0], -v[..., 1], v[..., 0]
    return out


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`a x b` over the last axis (broadcasting, unlike a slow generic `np.cross`)."""
    return np.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        -1,
    )


def _exp(w: np.ndarray) -> np.ndarray:
    """Rotation matrices `[..., 3, 3]` of axis-angle vectors `[..., 3]` (Rodrigues)."""
    th = np.sqrt((w * w).sum(-1))[..., None, None]
    small = th < 1e-9
    safe = np.where(small, 1.0, th)
    a = np.where(small, 1.0, np.sin(safe) / safe)
    c = np.where(small, 0.5, (1 - np.cos(safe)) / safe**2)
    k = _skew(w)
    return _EYE + a * k + c * (k @ k)


def _log(r: np.ndarray) -> np.ndarray:
    """Axis-angle vectors `[..., 3]` of rotations `[..., 3, 3]`, stable near 0 and pi."""
    f = r.reshape(*r.shape[:-2], 9)
    cos = np.clip((f[..., 0] + f[..., 4] + f[..., 8] - 1) / 2, -1, 1)
    v = (f[..., _LOG_A] - f[..., _LOG_B]) / 2
    sin = np.sqrt((v * v).sum(-1))
    out = v * (np.arctan2(sin, cos) / np.maximum(sin, 1e-12))[..., None]
    if cos.min() < -0.99 or sin.min() < 1e-9:
        out = np.where((sin < 1e-9)[..., None], v, out)
        near = cos < -0.99  # near pi the antisymmetric part vanishes: the axis comes from the symmetric part
        if near.any():
            sym = (r + np.swapaxes(r, -1, -2)) / 2 - cos[..., None, None] * _EYE
            idx = sym[..., _DIAG, _DIAG].argmax(-1)
            col = np.take_along_axis(sym, idx[..., None, None].repeat(3, -2), -1)[..., 0]
            axis = col / np.maximum(np.sqrt((col * col).sum(-1, keepdims=True)), 1e-12)
            axis = axis * np.where((axis * v).sum(-1, keepdims=True) < 0, -1.0, 1.0)
            out = np.where(near[..., None], axis * np.arctan2(sin, cos)[..., None], out)
    return out


def _polar(m: np.ndarray) -> np.ndarray:
    """The rotation closest to `m` (`[3, 3]`)."""
    u, _s, vh = np.linalg.svd(m)
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vh)) or 1.0])
    return (u * d) @ vh


@functools.cache
def _pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n, 1)


def _closed_form(g: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Park and Martin over all pairs (`G_i X B_i = G_j X B_j`); returns `X`'s rotation and translation."""
    i, j = _pairs(len(g))
    gi, gj, bi, bj = g[i], g[j], b[i], b[j]
    gjt = np.swapaxes(gj[:, :3, :3], 1, 2)
    ra = gjt @ gi[:, :3, :3]
    ta = (gjt @ (gi[:, :3, 3] - gj[:, :3, 3])[..., None])[..., 0]
    rb = bj[:, :3, :3] @ np.swapaxes(bi[:, :3, :3], 1, 2)
    tb = bj[:, :3, 3] - (rb @ bi[:, :3, 3][..., None])[..., 0]
    both = _log(np.concatenate((ra, rb)))
    alpha, beta = both[: len(ra)], both[len(ra) :]
    w = np.sin(np.minimum(np.sqrt((alpha * alpha).sum(-1)), math.pi / 2))  # pairs with no rotation say nothing
    rx = _polar((beta * w[:, None]).T @ alpha).T  # sum_p beta alpha^T = M gives R_X = polar(M)^T
    # (R_A - I) t_X = R_X t_B - t_A, stacked over pairs (normal equations: 3 x 3, well conditioned for real rotations)
    a = ra - _EYE
    rhs = tb @ rx.T - ta
    af = a.reshape(-1, 3)
    tx = np.linalg.solve(af.T @ af, af.T @ rhs.reshape(-1))
    return rx, tx


def _blocks(rx: np.ndarray, tx: np.ndarray, g: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`Y_i = G_i X B_i` for every view: rotations `[N, 3, 3]` and translations `[N, 3]`."""
    rg = g[:, :3, :3]
    return rg @ rx @ b[:, :3, :3], (rg @ (b[:, :3, 3] @ rx.T + tx)[..., None])[..., 0] + g[:, :3, 3]


def _y_init(rx: np.ndarray, tx: np.ndarray, g: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, t = _blocks(rx, tx, g, b)
    return _polar(r.sum(0)), t.mean(0)  # chordal mean of the rotations


def _pose_residual(
    s: tuple, g: np.ndarray, b: np.ndarray, lever: np.ndarray, *, jac: bool = True
) -> tuple[np.ndarray, np.ndarray | None]:
    """Residuals `[N, 6]` of `G_i X B_i = Y` for `s = (R_X, t_X, R_Y, t_Y)`, and the Jacobian `[N, 6, 12]`."""
    rx, tx, ry, ty = s
    n = len(g)
    r, t = _blocks(rx, tx, g, b)
    e = r @ ry.T
    res = np.concatenate((_log(e) * lever[:, None], t - ty), -1)
    if not jac:
        return res, None
    rg = g[:, :3, :3]
    z = np.zeros((n, 3, 3))
    eye = np.broadcast_to(_EYE, (n, 3, 3))
    lv = lever[:, None, None]
    top = np.concatenate((lv * rg, z, -lv * e, z), -1)  # d (rotation residual) / d (w_X, t_X, w_Y, t_Y)
    bot = np.concatenate((-rg @ _skew(b[:, :3, 3] @ rx.T), rg, z, -eye), -1)
    return res, np.concatenate((top, bot), 1)


def _huber(r: np.ndarray, scale: float) -> np.ndarray:
    a = np.abs(r)
    return np.sqrt(np.where(a < scale, 1.0, scale / np.maximum(a, 1e-30)))


def _cost(r: np.ndarray, scale: float) -> float:
    a = np.abs(r)
    return float(np.where(a < scale, 0.5 * a * a, scale * (a - 0.5 * scale)).sum())


def _step_pose(s: tuple, d: np.ndarray) -> tuple:
    """State after a step `d`: rotations by a left update `R <- exp(w) R`, translations added."""
    e = _exp(d[[0, 1, 2, 6, 7, 8]].reshape(2, 3))
    return e[0] @ s[0], s[1] + d[3:6], e[1] @ s[2], s[3] + d[9:12]


def _lm_pose(s: tuple, args: tuple, first: tuple | None = None) -> tuple[tuple, np.ndarray]:
    """Levenberg-Marquardt with an analytic Jacobian (left perturbations) and a Huber loss over the pose residuals."""
    r, j = first or _pose_residual(s, *args)
    r, j = r.reshape(-1), j.reshape(-1, 12)  # ty: ignore[unresolved-attribute]
    scale = float(np.maximum(np.median(np.abs(r)), 1e-12)) * 1.4826 * 3
    c = _cost(r, scale)
    lam = 1e-4
    for _ in range(_ITERS):
        w = _huber(r, scale)
        jw = j * w[:, None]
        h, gv = jw.T @ jw, jw.T @ (r * w)
        dh = np.maximum(h[_D12, _D12], 1e-12)
        done = True
        for _ in range(6):
            q = _step_pose(s, np.linalg.solve(h + lam * np.diag(dh), -gv))
            rq = _pose_residual(q, *args, jac=False)[0].reshape(-1)
            cq = _cost(rq, scale)
            if cq < c:
                gain, s, c, done = c - cq, q, cq, False
                r, j = _pose_residual(s, *args)
                r, j = r.reshape(-1), j.reshape(-1, 12)  # ty: ignore[unresolved-attribute]
                lam = max(lam / 3, 1e-9)
                break
            lam *= 5
        if done or gain < _TOL * c + 1e-18:  # ty: ignore[possibly-unresolved-reference]
            break
    return s, r


class _Pixels:
    """The joint reprojection problem, with its arrow-shaped normal equations solved by a Schur complement.

    State `(R_X, t_X, R_Y, t_Y, R_G, t_G)` with the per-view robot poses `G` as unknowns too (left updates): the pixel
    errors `board -> base (Y) -> gripper (G^-1) -> camera (X^-1) -> pixel` are divided by the corner noise, and each
    view's robot pose is tied to its measured one by the robot noise (so a view's robot error is not blamed on the
    corners). Every view's 6 own unknowns couple to the 12 shared ones only, so the `12 + 6N` system reduces to a
    `12 x 12` one plus `N` independent `6 x 6` blocks.
    """

    def __init__(self, g0, pts, k, px, ok, noise) -> None:  # noqa: ANN001
        self.g0, self.pts, self.k, self.px, self.ok = g0, pts, k, px, ok
        self.sp, self.sr, self.st = noise
        self.okf = ok.astype(_F64)
        self.pw = np.array([1 / self.sr] * 3 + [1 / self.st] * 3)  # prior weights
        self.n, self.m = len(g0), len(pts)

    def _project(self, s: tuple) -> tuple:
        rx, tx, ry, ty, rg, tg = s
        ryx = self.pts @ ry.T
        vb = ryx + ty - tg[:, None]  # base frame relative to the gripper origin [N, M, 3]
        v = vb @ rg - tx  # gripper frame (R_G^T vb), shifted by the camera origin
        return ryx, vb, v, v @ rx  # camera frame is R_X^T v

    def residual(self, s: tuple) -> np.ndarray:
        rg, tg = s[4], s[5]
        cam = self._project(s)[3]
        z = np.maximum(cam[..., 2], 1e-6)
        k = self.k
        uv = np.stack((k[0, 0] * cam[..., 0] / z + k[0, 2], k[1, 1] * cam[..., 1] / z + k[1, 2]), -1)
        pix = ((uv - self.px) * self.okf[..., None] / self.sp).reshape(self.n, -1)
        prior = np.concatenate(
            (_log(rg @ np.swapaxes(self.g0[:, :3, :3], 1, 2)) / self.sr, (tg - self.g0[:, :3, 3]) / self.st), -1
        )
        return np.concatenate((pix, prior), 1)  # [N, 2M + 6]

    def jacobian(self, s: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`(Jx [N, 2M, 12], Jg [N, 2M, 6], prior weights [6])` of the pixel residuals."""
        rx, _tx, _ry, _ty, rg, _tg = s
        ryx, vb, v, cam = self._project(s)
        n, m = self.n, self.m
        z = np.maximum(cam[..., 2], 1e-6)
        fx, fy = self.k[0, 0], self.k[1, 1]
        rxt = rx.T
        # d pixel / d (point in the gripper frame), rows [N, M, 2, 3]: (f / z) * (R_X^T row 0 - x / z * R_X^T row 2)
        a = np.empty((n, m, 2, 3))
        a[..., 0, :] = (fx / z)[..., None] * (rxt[0] - (cam[..., 0] / z)[..., None] * rxt[2])
        a[..., 1, :] = (fy / z)[..., None] * (rxt[1] - (cam[..., 1] / z)[..., None] * rxt[2])
        c = (a.reshape(n, 2 * m, 3) @ np.swapaxes(rg, 1, 2)).reshape(n, m, 2, 3)  # ... in the base frame
        w = (self.okf / self.sp)[..., None, None]
        # row (x) point: a^T [p]x = (a x p)^T; so the rotation columns are crosses of the rows with the points
        jx = np.concatenate((_cross(a, v[:, :, None]), -a, -_cross(c, ryx[None, :, None]), c), -1) * w
        jg = np.concatenate((_cross(c, vb[:, :, None]), -c), -1) * w
        return jx.reshape(n, 2 * m, 12), jg.reshape(n, 2 * m, 6), self.pw

    def step(self, s: tuple, res: np.ndarray, jac: tuple, lam: float, scale: float) -> tuple:
        jx, jg, pw = jac
        m = self.m
        w = _huber(res, scale)
        rw = res * w * w  # W r (the Huber weights squared: sqrt applied to the Jacobian rows)
        w2 = w * w
        wp = w2[:, 2 * m :]
        w2 = w2[:, : 2 * m]
        jxw, jgw = jx * w2[..., None], jg * w2[..., None]
        jxf = jxw.reshape(-1, 12)
        hxx = jxf.T @ jx.reshape(-1, 12)
        jxt = np.swapaxes(jxw, 1, 2)
        hxg = jxt @ jg
        hgg = np.swapaxes(jgw, 1, 2) @ jg
        hgg[:, _D6, _D6] += wp * pw * pw
        gx = jx.reshape(-1, 12).T @ rw[:, : 2 * m].reshape(-1)
        gg = (np.swapaxes(jg, 1, 2) @ rw[:, : 2 * m, None])[..., 0] + rw[:, 2 * m :] * pw
        hxx_d = hxx.copy()
        hxx_d[_D12, _D12] *= 1 + lam
        hgg_d = hgg.copy()
        hgg_d[:, _D6, _D6] *= 1 + lam
        # damping as in the dense solver: H + lam diag(H) (diagonals clamped away from zero)
        hgg_i = np.linalg.inv(hgg_d + 1e-12 * np.eye(6))
        hxg_i = hxg @ hgg_i  # [N, 12, 6]
        sc = hxx_d - np.einsum("nij,nkj->ik", hxg_i, hxg)
        rhs = -gx + np.einsum("nij,nj->i", hxg_i, gg)
        dx = np.linalg.solve(sc + 1e-12 * np.eye(12), rhs)
        dg = -(hgg_i @ (gg + np.einsum("nji,j->ni", hxg, dx))[..., None])[..., 0]
        rx, tx, ry, ty, rg, tg = s
        return (
            _exp(dx[0:3]) @ rx,
            tx + dx[3:6],
            _exp(dx[6:9]) @ ry,
            ty + dx[9:12],
            _exp(dg[:, :3]) @ rg,
            tg + dg[:, 3:],
        )

    def solve(self, s: tuple, scale: float = 2.0) -> tuple:
        r = self.residual(s)
        c = _cost(r, scale)
        jac = self.jacobian(s)
        lam = 1e-4
        for _ in range(_ITERS):
            done = True
            for _ in range(6):
                q = self.step(s, r, jac, lam, scale)
                rq = self.residual(q)
                cq = _cost(rq, scale)
                if cq < c:
                    gain, s, r, c, done = c - cq, q, rq, cq, False
                    jac = self.jacobian(s)
                    lam = max(lam / 3, 1e-9)
                    break
                lam *= 5
            if done or gain < _TOL * c + 1e-18:  # ty: ignore[possibly-unresolved-reference]
                break
        return s


def _checked_poses(
    robot_poses: torch.Tensor, board_poses: torch.Tensor, mode: str, refine: str
) -> tuple[np.ndarray, np.ndarray]:
    """The validated arguments of `hand_eye` and its two pose stacks (the robot's inverted for `eye_to_hand`)."""
    if mode not in _MODES:
        raise InputError(f"mode must be one of {_MODES}; got {mode!r}")
    if refine not in ("auto", "pose", "reprojection", "none"):
        raise InputError(f"refine must be auto, pose, reprojection or none; got {refine!r}")
    g, b = _poses(robot_poses, "robot_poses"), _poses(board_poses, "board_poses")
    if len(g) != len(b) or len(g) < 3:
        raise InputError(f"need the same number (>= 3) of robot and board poses; got {len(g)} and {len(b)}")
    return (np.linalg.inv(g) if mode == "eye_to_hand" else g), b


def hand_eye(
    robot_poses: torch.Tensor,
    board_poses: torch.Tensor,
    *,
    mode: str = "eye_in_hand",
    refine: str = "auto",
    object_points: torch.Tensor | None = None,
    image_points: torch.Tensor | None = None,
    intrinsics: torch.Tensor | None = None,
    corner_noise: float = 0.3,
    robot_noise: tuple[float, float] | None = None,
) -> HandEye:
    """Hand-eye calibration from `N >= 3` views of a calibration board (at least two with different rotation axes).

    Args:
        robot_poses: `[N, 4, 4]` gripper -> base (forward kinematics). For `eye_to_hand` also gripper -> base (the
            function inverts them).
        board_poses: `[N, 4, 4]` board -> camera, e.g. from `calibration.find_board` and a PnP solve; the same units
            as the robot translations.
        mode: `"eye_in_hand"` (camera on the gripper, board fixed) or `"eye_to_hand"` (camera fixed, board on the
            gripper).
        refine: `"auto"` (reprojection when the corners are given, else pose), `"pose"`, `"reprojection"` or
            `"none"` (closed form only).
        object_points: `[M, 3]` board corner coordinates in the board frame, for `refine="reprojection"`.
        image_points: `[N, M, 2]` the detected corners of every view in pixels (NaN where not seen).
        intrinsics: `[3, 3]` pinhole matrix of undistorted pixels (undistort the corners first).
        corner_noise: Standard deviation of a detected corner in pixels (reprojection refinement).
        robot_noise: `(degrees, translation)` standard deviation of one robot pose (reprojection refinement); the
            translation is in the poses' units. Default: 0.05 degrees, 0.04 % of the board distance.
            The reprojection refinement treats every robot pose as noisy (it is refined too), weighted by this, which
            makes it right whether the corners or the robot dominate the error.

    Returns:
        A `HandEye`; `matrix` is `X`, see the module docstring.
    """
    g, b = _checked_poses(robot_poses, board_poses, mode, refine)
    have_px = object_points is not None and image_points is not None and intrinsics is not None
    if refine == "reprojection" and not have_px:
        raise InputError("refine='reprojection' needs object_points, image_points and intrinsics")
    method = "reprojection" if refine in ("auto", "reprojection") and have_px else "pose"
    if refine == "none":
        method = "park"
    rx, tx = _closed_form(g, b)
    ry, ty = _y_init(rx, tx, g, b)
    state = (rx, tx, ry, ty)
    used = np.ones(len(g), dtype=bool)
    lever = np.full(len(g), max(float(np.median(np.linalg.norm(b[:, :3, 3], axis=-1))), 1e-9))
    first = _pose_residual(state, g, b, lever, jac=method == "pose")
    rmse = float(np.sqrt((first[0] ** 2).mean()))  # the closed form's residual (method park)
    if method != "park":
        mag = np.linalg.norm(first[0], axis=-1)
        med = np.median(mag)
        keep = mag <= max(med + 4 * 1.4826 * np.median(np.abs(mag - med)), 1e-9)
        if int(keep.sum()) >= 3:  # robust selection: a view far above the rest is left out
            used = keep
            if not keep.all():
                first = None
        if method == "pose":
            state, res = _lm_pose(state, (g[used], b[used], lever[used]), first)
            rmse = float(np.sqrt((res**2).mean()))
        else:
            pts, px, k = (
                np.asarray(torch.as_tensor(a).to(torch.float64).numpy())
                for a in (object_points, image_points, intrinsics)
            )
            if px.shape[:2] != (len(g), len(pts)) or k.shape != (3, 3):
                raise InputError("image_points must be [N, M, 2] for object_points [M, 3] and intrinsics [3, 3]")
            ok = np.isfinite(px).all(-1)
            if int(ok.sum(1).min()) < 4:  # ty: ignore[invalid-argument-type]
                raise InputError("every view needs at least 4 detected corners")
            sr, st = robot_noise or (0.05, 4e-4 * float(lever[0]))
            gu = g[used]
            prob = _Pixels(gu, pts, k, np.nan_to_num(px)[used], ok[used], (corner_noise, math.radians(sr), st))
            joint = prob.solve((*state, gu[:, :3, :3], gu[:, :3, 3]))
            state = joint[:4]
            pix = prob.residual(joint)[:, : 2 * len(pts)]
            rmse = float(np.sqrt((pix**2).sum() / (2 * ok[used].sum()))) * corner_noise
    mx, my = np.eye(4), np.eye(4)
    mx[:3, :3], mx[:3, 3], my[:3, :3], my[:3, 3] = state
    return HandEye(
        torch.from_numpy(mx),
        torch.from_numpy(my),
        torch.tensor(rmse, dtype=torch.float64),
        torch.from_numpy(used),
        method,
    )
