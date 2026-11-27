# ruff: noqa: PLR0913, PLR0917, PLR2004, C901, TRY003, EM101, EM102 - solver arguments, numeric thresholds, short input errors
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

import math
from dataclasses import dataclass

import torch

from fastforks._core.errors import InputError
from fastforks._core.outputs import short_repr
from fastforks.calibration._solve import rodrigues, skew

__all__ = ["HandEye", "hand_eye"]

_F64 = torch.float64
_MODES = ("eye_in_hand", "eye_to_hand")
_ITERS = 30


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


def _poses(x: object, name: str) -> torch.Tensor:
    t = torch.as_tensor(x).to(_F64)
    if t.ndim == 2 and t.shape == (4, 4):
        t = t[None]
    if t.ndim != 3 or t.shape[1:] != (4, 4):
        raise InputError(f"{name} must be [N, 4, 4] homogeneous poses; got {tuple(t.shape)}")
    if not torch.isfinite(t).all():
        raise InputError(f"{name} contains NaN or Inf")
    return t


def _log(r: torch.Tensor) -> torch.Tensor:
    """Axis-angle vectors `[..., 3]` of rotations `[..., 3, 3]`, stable near 0 and pi."""
    cos = ((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    v = torch.stack((r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]), -1) / 2
    sin = v.norm(dim=-1)
    theta = torch.atan2(sin, cos)
    out = v * (theta / sin.clamp_min(1e-12))[..., None]
    out = torch.where((sin < 1e-9)[..., None], v, out)
    if bool((cos < -0.99).any()):  # near pi the antisymmetric part vanishes: the axis comes from the symmetric part
        sym = (r + r.transpose(-1, -2)) / 2 - cos[..., None, None] * torch.eye(3, dtype=r.dtype)
        col = sym.gather(-1, sym.diagonal(dim1=-2, dim2=-1).argmax(-1)[..., None, None].expand(*sym.shape[:-2], 3, 1))
        axis = col[..., 0] / col[..., 0].norm(dim=-1, keepdim=True).clamp_min(1e-12)
        axis = axis * torch.where((axis * v).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        out = torch.where((cos < -0.99)[..., None], axis * theta[..., None], out)
    return out


def _closed_form(g: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Park and Martin over all pairs (`G_i X B_i = G_j X B_j`); returns `X`'s rotation and translation."""
    n = len(g)
    i, j = torch.triu_indices(n, n, 1)
    ra = g[j, :3, :3].transpose(1, 2) @ g[i, :3, :3]
    ta = g[j, :3, :3].transpose(1, 2) @ (g[i, :3, 3] - g[j, :3, 3])[..., None]
    rb = b[j, :3, :3] @ b[i, :3, :3].transpose(1, 2)
    tb = (b[j, :3, 3] - (rb @ b[i, :3, 3][..., None])[..., 0])[..., None]
    alpha, beta = _log(ra), _log(rb)
    w = alpha.norm(dim=-1).clamp(max=math.pi / 2).sin()  # pairs with no rotation say nothing
    m = torch.einsum("p,pi,pj->ij", w, beta, alpha)
    u, _s, vh = torch.linalg.svd(m)
    d = torch.diag(torch.tensor([1.0, 1.0, float(torch.linalg.det(u @ vh).sign())], dtype=_F64))
    rx = u @ d @ vh  # sum_p beta alpha^T = M gives R_X = (M^T M)^(-1/2) M^T, i.e. the orthogonal polar factor
    rx = rx.T
    # (R_A - I) t_X = R_X t_B - t_A, stacked over pairs
    lhs = (ra - torch.eye(3, dtype=_F64)).reshape(-1, 3)
    rhs = (rx @ tb - ta).reshape(-1)
    tx = torch.linalg.lstsq(lhs, rhs[:, None]).solution[:, 0]
    return rx, tx


def _blocks(rx: torch.Tensor, tx: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`Y_i = G_i X B_i` for every view: rotations `[N, 3, 3]` and translations `[N, 3]`."""
    r = g[:, :3, :3] @ rx @ b[:, :3, :3]
    t = (g[:, :3, :3] @ (rx @ b[:, :3, 3, None] + tx[:, None])[..., 0, None])[..., 0] + g[:, :3, 3]
    return r, t


def _y_init(rx: torch.Tensor, tx: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r, t = _blocks(rx, tx, g, b)
    # chordal mean of the rotations
    u, _, vh = torch.linalg.svd(r.sum(0))
    d = torch.diag(torch.tensor([1.0, 1.0, float(torch.linalg.det(u @ vh).sign())], dtype=_F64))
    return u @ d @ vh, t.mean(0)


def _pose_residual(
    s: tuple, g: torch.Tensor, b: torch.Tensor, lever: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Residuals `[N, 6]` of `G_i X B_i = Y` for `s = (R_X, t_X, R_Y, t_Y)`, and the Jacobian `[N, 6, 12]`."""
    rx, tx, ry, ty = s
    n = len(g)
    r, t = _blocks(rx, tx, g, b)
    e = r @ ry.T
    res = torch.cat((_log(e) * lever[:, None], t - ty), -1)
    rg = g[:, :3, :3]
    z = torch.zeros(n, 3, 3, dtype=_F64)
    eye = torch.eye(3, dtype=_F64).expand(n, 3, 3)
    lv = lever[:, None, None]
    top = torch.cat((lv * rg, z, -lv * e, z), -1)  # d (rotation residual) / d (w_X, t_X, w_Y, t_Y)
    bot = torch.cat((-rg @ skew((rx @ b[:, :3, 3, None])[..., 0]), rg, z, -eye), -1)
    return res, torch.cat((top, bot), 1)


def _pixel_residual(
    s: tuple, g0: torch.Tensor, pts: torch.Tensor, k: torch.Tensor, px: torch.Tensor, ok: torch.Tensor, noise: tuple
) -> tuple[torch.Tensor, torch.Tensor]:
    """Residuals `[N * M * 2 + N * 6]` and the Jacobian `[., 12 + 6 N]` of the reprojection problem.

    State `(R_X, t_X, R_Y, t_Y, R_G, t_G)` with the per-view robot poses `G` as unknowns too (left updates): the pixel
    errors `board -> base (Y) -> gripper (G^-1) -> camera (X^-1) -> pixel` are divided by the corner noise, and each
    view's robot pose is tied to its measured one by the robot noise (so a view's robot error is not blamed on the
    corners). `noise = (corner px, robot rad, robot translation)`.
    """
    rx, tx, ry, ty, rg, tg = s
    n, m = len(rg), len(pts)
    sp, sr, st = noise
    ryx = pts @ ry.T  # [M, 3]
    vb = ryx + ty - tg[:, None]  # base frame relative to the gripper origin [N, M, 3]
    rgt = rg.transpose(1, 2)
    q = torch.einsum("nij,nmj->nmi", rgt, vb)  # gripper frame
    v = q - tx
    cam = v @ rx  # R_X^T v
    z = cam[..., 2].clamp_min(1e-6)
    fx, fy = k[0, 0], k[1, 1]
    res = torch.stack((fx * cam[..., 0] / z + k[0, 2], fy * cam[..., 1] / z + k[1, 2]), -1) - px
    dproj = torch.zeros(n, m, 2, 3, dtype=_F64)
    dproj[..., 0, 0], dproj[..., 0, 2] = fx / z, -fx * cam[..., 0] / z**2
    dproj[..., 1, 1], dproj[..., 1, 2] = fy / z, -fy * cam[..., 1] / z**2
    rxt = rx.T
    d_ty = rgt[:, None].expand(n, m, 3, 3)
    dp_x = torch.cat((rxt @ skew(v), -rxt.expand(n, m, 3, 3)), -1)  # w_X, t_X
    dp_y = rxt @ torch.cat((-d_ty @ skew(ryx)[None], d_ty), -1)  # w_Y, t_Y
    dp_g = rxt @ torch.cat((rgt[:, None] @ skew(vb), -d_ty), -1)  # w_G, t_G (left update of G)
    jx = dproj @ torch.cat((dp_x, dp_y), -1) * ok[..., None, None]
    jg = dproj @ dp_g * ok[..., None, None]  # [N, M, 2, 6]
    jac = torch.zeros(n * m * 2 + n * 6, 12 + 6 * n, dtype=_F64)
    jac[: n * m * 2, :12] = jx.reshape(-1, 12)
    jg_blocks = jac[: n * m * 2, 12:].view(n, m * 2, n, 6)
    jg_blocks[torch.arange(n), :, torch.arange(n)] = jg.reshape(n, m * 2, 6)
    # robot priors: (log(R_G' R_G0^T), t_G' - t_G0) relative to the measurement
    prior = torch.cat((_log(rg @ g0[:, :3, :3].transpose(1, 2)) / sr, (tg - g0[:, :3, 3]) / st), -1)
    pj = jac[n * m * 2 :, 12:].view(n, 6, n, 6)
    eye6 = torch.diag(torch.cat((torch.full((3,), 1 / sr), torch.full((3,), 1 / st))).to(_F64))
    pj[torch.arange(n), :, torch.arange(n)] = eye6
    jac[: n * m * 2] /= sp
    res = torch.cat(((res * ok[..., None] / sp).reshape(-1), prior.reshape(-1)))
    return res, jac


def _step(s: tuple, d: torch.Tensor) -> tuple:
    """State after a step `d`: rotations by a left update `R <- exp(w) R`, translations added."""
    rx, tx, ry, ty = s[:4]
    out = (rodrigues(d[0:3]) @ rx, tx + d[3:6], rodrigues(d[6:9]) @ ry, ty + d[9:12])
    if len(s) == 6:
        dg = d[12:].reshape(-1, 6)
        out += (rodrigues(dg[:, :3]) @ s[4], s[5] + dg[:, 3:])
    return out


def _lm(fun: object, s0: tuple, *, args: tuple, scale: float | None = None) -> tuple:
    """Levenberg-Marquardt with an analytic Jacobian (left perturbations) and a Huber loss (`scale`: its threshold)."""

    def f(s: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        r, j = fun(s, *args)  # ty: ignore[call-non-callable]
        return r.reshape(-1), j.reshape(len(r.reshape(-1)), -1)

    s = s0
    r, j = f(s)
    scale = scale or float(r.abs().median().clamp_min(1e-12)) * 1.4826 * 3

    def cost(res: torch.Tensor) -> float:
        a = res.abs()
        return float(torch.where(a < scale, 0.5 * a**2, scale * (a - 0.5 * scale)).sum())

    c = cost(r)
    lam = 1e-4
    for _ in range(_ITERS):
        w = torch.where(r.abs() < scale, torch.ones_like(r), scale / r.abs().clamp_min(1e-30)).sqrt()
        jw = j * w[:, None]
        h, gv = jw.T @ jw, jw.T @ (r * w)
        done = True
        for _ in range(6):
            step = torch.linalg.solve(h + lam * torch.diag(h.diagonal().clamp_min(1e-12)), -gv)
            q = _step(s, step)
            rq, jq = f(q)
            cq = cost(rq)
            if cq < c:
                gain, s, r, j, c, done = c - cq, q, rq, jq, cq, False
                lam = max(lam / 3, 1e-9)
                break
            lam *= 5
        if done or gain < 1e-9 * c + 1e-18:
            break
    return s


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
    if mode not in _MODES:
        raise InputError(f"mode must be one of {_MODES}; got {mode!r}")
    if refine not in ("auto", "pose", "reprojection", "none"):
        raise InputError(f"refine must be auto, pose, reprojection or none; got {refine!r}")
    g, b = _poses(robot_poses, "robot_poses"), _poses(board_poses, "board_poses")
    if len(g) != len(b) or len(g) < 3:
        raise InputError(f"need the same number (>= 3) of robot and board poses; got {len(g)} and {len(b)}")
    if mode == "eye_to_hand":
        g = torch.linalg.inv(g)
    have_px = object_points is not None and image_points is not None and intrinsics is not None
    if refine == "reprojection" and not have_px:
        raise InputError("refine='reprojection' needs object_points, image_points and intrinsics")
    method = "reprojection" if refine in ("auto", "reprojection") and have_px else "pose"
    if refine == "none":
        method = "park"
    rx, tx = _closed_form(g, b)
    ry, ty = _y_init(rx, tx, g, b)
    state = (rx, tx, ry, ty)
    used = torch.ones(len(g), dtype=torch.bool)
    lever = b[:, :3, 3].norm(dim=-1).median().clamp_min(1e-9).expand(len(g))
    rmse = _pose_residual(state, g, b, lever)[0].pow(2).mean().sqrt()  # the closed form's residual (method park)
    if method != "park":
        mag = _pose_residual(state, g, b, lever)[0].norm(dim=-1)
        med = mag.median()
        keep = mag <= (med + 4 * 1.4826 * (mag - med).abs().median()).clamp_min(1e-9)
        if int(keep.sum()) >= 3:  # robust selection: a view far above the rest is left out
            used = keep
        if method == "pose":
            args = (g[used], b[used], lever[used])
            state = _lm(_pose_residual, state, args=args)
            rmse = _pose_residual(state, *args)[0].pow(2).mean().sqrt()
        else:
            pts, px, k = (torch.as_tensor(a).to(_F64) for a in (object_points, image_points, intrinsics))
            if px.shape[:2] != (len(g), len(pts)) or k.shape != (3, 3):
                raise InputError("image_points must be [N, M, 2] for object_points [M, 3] and intrinsics [3, 3]")
            ok = torch.isfinite(px).all(-1)
            if int(ok.sum(1).min()) < 4:
                raise InputError("every view needs at least 4 detected corners")
            sr, st = robot_noise or (0.05, 4e-4 * float(lever[0]))
            noise = (corner_noise, math.radians(sr), st)
            gu = g[used]
            joint = _lm(
                _pixel_residual,
                (*state, gu[:, :3, :3], gu[:, :3, 3]),
                args=(gu, pts, k, torch.nan_to_num(px)[used], ok[used], noise),
                scale=2.0,
            )
            state = joint[:4]
            rmse = (
                _pixel_residual(joint, gu, pts, k, torch.nan_to_num(px)[used], ok[used], noise)[0][: -6 * len(gu)]
                .pow(2)
                .sum()
                / (2 * ok[used].sum())
            ).sqrt() * corner_noise
    mx, my = torch.eye(4, dtype=_F64), torch.eye(4, dtype=_F64)
    mx[:3, :3], mx[:3, 3], my[:3, :3], my[:3, 3] = state
    return HandEye(mx, my, rmse, used, method)
