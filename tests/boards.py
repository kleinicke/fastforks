"""Synthetic checkerboard photos with exact corners, for the calibration tests and `tools/bench_calibration.py`.

The board has `cols x rows` inner corners, `cols + 1 x rows + 1` squares (square `(-1, -1)` dark, as corner 0's
outer neighbour), a white margin of one square and a grey background. Each pixel is the mean of `ss x ss`
sub-pixel rays of the camera (any `stereo.geometry` model) cut with the board plane, then blurred, noised and
quantised to uint8. `render_charuco` / `charuco_views` do the same with a ChArUco board's image as the texture
(bilinear), with a white margin of one square.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as tf

if TYPE_CHECKING:
    from fastforks.calibration import Charuco
    from fastforks.stereo.geometry.cameras import Camera


def object_points(board: tuple[int, int], square: float) -> np.ndarray:
    cols, rows = board
    v, u = np.mgrid[:rows, :cols]
    return np.stack((u.ravel() * square, v.ravel() * square, np.zeros(cols * rows)), -1)


def rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def random_pose(  # noqa: PLR0913 - the board, the camera and the pose range
    cam: Camera,
    board: tuple[int, int],
    square: float,
    rng: np.random.Generator,
    *,
    tilt: float = 45.0,
    fill: tuple[float, float] = (0.35, 0.7),
    margin: float = 0.04,
    min_spacing: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """A board-to-camera pose `(R, t)` with all corners (and one square around) inside the image and neighbouring
    corners at least `min_spacing` pixels apart (a grazing view of a tiny board is not a usable calibration shot)."""
    cols, rows = board
    centre = np.array([(cols - 1) / 2 * square, (rows - 1) / 2 * square, 0.0])
    outline = np.array([[-1, -1, 0], [cols, -1, 0], [-1, rows, 0], [cols, rows, 0]], dtype=np.float64) * square
    for _ in range(1000):
        axis = np.array([rng.normal(), rng.normal(), 0.0])
        r = rotation(axis, math.radians(rng.uniform(0, tilt))) @ rotation([0, 0, 1], rng.uniform(-0.4, 0.4))
        if rng.random() < 0.5:
            r = r @ rotation([0, 0, 1], math.pi)
        extent = max(cols + 1, rows + 1) * square
        span = rng.uniform(*fill) * cam.width
        dist = cam.fx * extent / span
        target = np.array([rng.uniform(0.25, 0.75) * cam.width, rng.uniform(0.25, 0.75) * cam.height])
        ray = np.asarray(cam.unproject(target[None])[0][0])
        t = dist * ray / ray[2] - r @ centre
        pts = outline @ r.T + t
        if (pts[:, 2] <= 0).any():
            continue
        uv, ok = cam.project(pts)
        uv = np.asarray(uv)
        lo, hi = margin * np.array([cam.width, cam.height]), (1 - margin) * np.array([cam.width, cam.height])
        if not (np.asarray(ok).all() and (uv >= lo).all() and (uv <= hi).all()):
            continue
        if min_spacing > 0:
            grid = np.asarray(cam.project(object_points(board, square) @ r.T + t)[0]).reshape(rows, cols, 2)
            gaps = np.concatenate((np.diff(grid, axis=0).reshape(-1, 2), np.diff(grid, axis=1).reshape(-1, 2)))
            if np.linalg.norm(gaps, axis=-1).min() < min_spacing:
                continue
        return r, t
    msg = "no valid board pose found"
    raise RuntimeError(msg)


def _rays(cam: Camera, xs: torch.Tensor, ys: torch.Tensor, step: float = 2.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Rays `[len(ys), len(xs), 3]` (z = 1) at the pixels `xs x ys`: unprojected on a grid of `step` pixels and
    interpolated bilinearly (the distortion is smooth; this keeps iterative undistortion cheap)."""
    gx = torch.arange(-2.0, cam.width + 2 + step, step, dtype=torch.float64)
    gy = torch.arange(-2.0, cam.height + 2 + step, step, dtype=torch.float64)
    coarse = torch.stack(torch.meshgrid(gx, gy, indexing="xy"), -1)
    rays, ok = cam.unproject(coarse)
    ok = ok & (rays[..., 2] > 1e-3)
    m = torch.cat((rays[..., :2] / rays[..., 2:], ok[..., None].to(torch.float64)), -1)  # [Hc, Wc, 3]
    m = torch.nan_to_num(m, nan=0.0).permute(2, 0, 1)[None]
    fx = (xs - gx[0]) / (gx[-1] - gx[0]) * 2 - 1
    fy = (ys - gy[0]) / (gy[-1] - gy[0]) * 2 - 1
    grid = torch.stack(torch.meshgrid(fx, fy, indexing="xy"), -1)[None]
    f = tf.grid_sample(m, grid, mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
    out = torch.cat((f[..., :2], torch.ones_like(f[..., :1])), -1)
    return out, f[..., 2] > 0.999


_RAYS: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _hits(cam: Camera, r: np.ndarray, t: np.ndarray, ss: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Board-plane points `[H * ss, W * ss, 3]` hit by the camera's sub-pixel rays and where they are valid."""
    h, w = cam.height, cam.width
    off = (torch.arange(ss, dtype=torch.float64) + 0.5) / ss - 0.5
    ys = (torch.arange(h, dtype=torch.float64)[:, None] + off[None]).reshape(-1)
    xs = (torch.arange(w, dtype=torch.float64)[:, None] + off[None]).reshape(-1)
    key = (repr(cam), ss)
    if key not in _RAYS:  # the rays depend on the camera only: one unprojection per camera
        _RAYS[key] = _rays(cam, xs, ys)
    rays, ok = _RAYS[key]
    rt, tt = torch.from_numpy(r), torch.from_numpy(t)
    d = rays @ rt  # ray in board coordinates: X_b = R^T (s * ray - t)
    o = -(tt @ rt)
    s = -o[2] / d[..., 2]
    return o + s[..., None] * d, ok & (s > 0) & torch.isfinite(s)


def _degrade(val: torch.Tensor, cam: Camera, *, ss: int, blur: float, noise: float, seed: int) -> np.ndarray:  # noqa: PLR0913
    """The photo `[H, W]` uint8 of sub-pixel values `val`: box-filtered, Gaussian blur, noise."""
    h, w = cam.height, cam.width
    img = val.reshape(h, ss, w, ss).mean((1, 3))[None, None]
    if blur > 0:
        k = torch.arange(-3, 4, dtype=torch.float64)
        g = torch.exp(-0.5 * (k / blur) ** 2)
        g = g / g.sum()
        img = tf.conv2d(tf.pad(img, (3, 3, 0, 0), mode="replicate"), g.view(1, 1, 1, 7))
        img = tf.conv2d(tf.pad(img, (0, 0, 3, 3), mode="replicate"), g.view(1, 1, 7, 1))
    gen = torch.Generator().manual_seed(seed)
    img = img + noise * torch.randn(img.shape, generator=gen, dtype=torch.float64)
    return (img[0, 0].clamp(0, 1) * 255).round().to(torch.uint8).numpy()


def render_charuco(  # noqa: PLR0913 - the scene and the image degradations
    cam: Camera,
    spec: Charuco,
    r: np.ndarray,
    t: np.ndarray,
    *,
    ss: int = 3,
    blur: float = 0.6,
    noise: float = 0.01,
    seed: int = 0,
    px: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """`(image [H, W] uint8, corners [ids, 2])` of a ChArUco board at pose `(r, t)` (texture `spec.image(px)`)."""
    sx, sy = spec.squares
    hit, ok = _hits(cam, r, t, ss)
    tex = torch.from_numpy(spec.image(px)).to(torch.float64)[None, None] / 255
    gx = hit[..., 0] / (sx * spec.square) * 2 - 1
    gy = hit[..., 1] / (sy * spec.square) * 2 - 1
    grid = torch.stack((gx, gy), -1).reshape(1, cam.height * ss, cam.width * ss, 2)
    v = tf.grid_sample(tex - 1, grid, mode="bilinear", padding_mode="zeros", align_corners=False).reshape(-1) + 1
    i, j = (hit[..., 0] / spec.square).reshape(-1), (hit[..., 1] / spec.square).reshape(-1)
    near = (i >= -1) & (i <= sx + 1) & (j >= -1) & (j <= sy + 1)
    val = torch.where(ok.reshape(-1) & near, 0.12 + 0.8 * v, 0.5)
    img = _degrade(val, cam, ss=ss, blur=blur, noise=noise, seed=seed)
    uv, _ = cam.project(spec.object_points() @ r.T + t)
    return img, np.asarray(uv, dtype=np.float64)


def charuco_views(  # noqa: PLR0913 - the scene and the pose range
    cam: Camera, spec: Charuco, n: int, seed: int, *, partial: int = 3, ss: int = 3, **kw: float
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """`n` random ChArUco views, every `partial`-th shifted so part of the board leaves the image: images and GT
    corners (all ids; those outside the image too)."""
    rng = np.random.default_rng(seed)
    imgs, corners = [], []
    for k in range(n):
        r, t = random_pose(cam, spec.corners, spec.square, rng, **kw)
        if partial and k % partial == partial - 1:
            t = t + np.array([8.3, 3.3, 0.0]) * spec.square
        img, uv = render_charuco(cam, spec, r, t, ss=ss, seed=seed * 1000 + k)
        imgs.append(img)
        corners.append(uv)
    return imgs, corners


def render(  # noqa: PLR0913 - the scene and the image degradations
    cam: Camera,
    board: tuple[int, int],
    square: float,
    r: np.ndarray,
    t: np.ndarray,
    *,
    ss: int = 3,
    blur: float = 0.6,
    noise: float = 0.01,
    seed: int = 0,
    contrast: tuple[float, float] = (0.12, 0.92),
) -> tuple[np.ndarray, np.ndarray]:
    """`(image [H, W] uint8, corners [cols * rows, 2])` of the board at pose `(r, t)` (board-to-camera)."""
    cols, rows = board
    h, w = cam.height, cam.width
    off = (torch.arange(ss, dtype=torch.float64) + 0.5) / ss - 0.5
    ys = (torch.arange(h, dtype=torch.float64)[:, None] + off[None]).reshape(-1)
    xs = (torch.arange(w, dtype=torch.float64)[:, None] + off[None]).reshape(-1)
    key = (repr(cam), ss)
    if key not in _RAYS:  # the rays depend on the camera only: one unprojection per camera
        _RAYS[key] = _rays(cam, xs, ys)
    rays, ok = _RAYS[key]
    rt, tt = torch.from_numpy(r), torch.from_numpy(t)
    d = rays @ rt  # ray in board coordinates: X_b = R^T (s * ray - t)
    o = -(tt @ rt)
    s = -o[2] / d[..., 2]
    hit = o + s[..., None] * d
    ok = ok & (s > 0) & torch.isfinite(s)
    i, j = torch.floor(hit[..., 0] / square), torch.floor(hit[..., 1] / square)
    on_squares = (i >= -1) & (i <= cols - 1) & (j >= -1) & (j <= rows - 1)
    on_board = (i >= -2) & (i <= cols) & (j >= -2) & (j <= rows)
    dark = torch.remainder(i + j, 2) == 0
    lo, hi = contrast
    val = torch.full_like(s, 0.5)
    val = torch.where(on_board & ok, hi, val)
    val = torch.where(on_squares & dark & ok, lo, val)
    img = val.reshape(h, ss, w, ss).mean((1, 3))[None, None]
    if blur > 0:
        k = torch.arange(-3, 4, dtype=torch.float64)
        g = torch.exp(-0.5 * (k / blur) ** 2)
        g = g / g.sum()
        img = tf.conv2d(tf.pad(img, (3, 3, 0, 0), mode="replicate"), g.view(1, 1, 1, 7))
        img = tf.conv2d(tf.pad(img, (0, 0, 3, 3), mode="replicate"), g.view(1, 1, 7, 1))
    gen = torch.Generator().manual_seed(seed)
    img = img + noise * torch.randn(img.shape, generator=gen, dtype=torch.float64)
    out = (img[0, 0].clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    uv, _ = cam.project(object_points(board, square) @ r.T + t)
    return out, np.asarray(uv, dtype=np.float64)


def views(  # noqa: PLR0913 - the scene and the pose range
    cam: Camera, board: tuple[int, int], square: float, n: int, seed: int, *, ss: int = 3, **kw: float
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """`n` random views (`kw`: `random_pose` ranges, `ss`: supersampling): images, GT corners and poses."""
    rng = np.random.default_rng(seed)
    imgs, corners, poses = [], [], []
    for k in range(n):
        r, t = random_pose(cam, board, square, rng, **kw)
        img, uv = render(cam, board, square, r, t, ss=ss, seed=seed * 1000 + k)
        imgs.append(img)
        corners.append(uv)
        poses.append((r, t))
    return imgs, corners, poses


def rig_views(  # noqa: PLR0913, PLR0917 - the rig, the board and the pose range
    cams: list[Camera],
    rel: list[tuple[np.ndarray, np.ndarray]],
    board: tuple[int, int],
    square: float,
    n: int,
    seed: int,
    *,
    margin: float = 0.03,
    ss: int = 3,
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
    """`n` synchronised views of a rig (`rel[c]`: camera-0 -> camera-c `(R, t)`): per camera images and corners."""
    rng = np.random.default_rng(seed)
    cols, rows = board
    outline = np.array([[-1, -1, 0], [cols, -1, 0], [-1, rows, 0], [cols, rows, 0]], dtype=np.float64) * square
    imgs: list[list[np.ndarray]] = [[] for _ in cams]
    corners: list[list[np.ndarray]] = [[] for _ in cams]
    k = 0
    while len(imgs[0]) < n:
        r0, t0 = random_pose(cams[0], board, square, rng, fill=(0.3, 0.55))
        ok = True
        for cam, (rc, tc) in zip(cams[1:], rel[1:], strict=True):
            pts = outline @ (rc @ r0).T + (rc @ t0 + tc)
            uv, valid = cam.project(pts)
            uv = np.asarray(uv)
            lo, hi = margin * np.array([cam.width, cam.height]), (1 - margin) * np.array([cam.width, cam.height])
            ok &= bool((pts[:, 2] > 0).all() and np.asarray(valid).all() and (uv >= lo).all() and (uv <= hi).all())
        if not ok:
            continue
        for c, (cam, (rc, tc)) in enumerate(zip(cams, rel, strict=True)):
            img, uv = render(cam, board, square, rc @ r0, rc @ t0 + tc, ss=ss, seed=seed * 1000 + 10 * k + c)
            imgs[c].append(img)
            corners[c].append(uv)
        k += 1
    return imgs, corners


def camera_error(true: Camera, est: Camera, seen: list[np.ndarray], step: int = 8) -> tuple[float, float]:
    """Mean / max pixel distance between the true and the estimated camera's projections of the same rays.

    Taken after the best rotation between both (a camera's orientation trades off against the board poses), over a
    `step` pixel grid no farther from the principal point than an observed corner (beyond, distortion terms are an
    extrapolation).
    """
    ys, xs = np.mgrid[step // 2 : true.height : step, step // 2 : true.width : step]
    px = np.stack((xs.ravel(), ys.ravel()), -1).astype(np.float64)
    reach = max(np.linalg.norm(c - (true.cx, true.cy), axis=1).max() for c in seen)
    px = px[np.linalg.norm(px - (true.cx, true.cy), axis=1) <= reach]
    a, b = (np.asarray(c.unproject(px)[0]) for c in (true, est))
    a, b = a / np.linalg.norm(a, axis=1, keepdims=True), b / np.linalg.norm(b, axis=1, keepdims=True)
    u, _, vt = np.linalg.svd(a.T @ b)
    r = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt  # R b ~ a
    uv, _ = est.project(a @ r)  # R^T a
    e = np.linalg.norm(np.asarray(uv) - px, axis=1)
    return float(e.mean()), float(e.max())
