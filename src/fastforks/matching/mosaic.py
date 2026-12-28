"""Planar mosaic: overlapping photos of a flat scene taken from different places -> one image of the plane.

For whiteboards, walls, posters, documents, maps, microscope slides and nadir drone photos of flat ground: the
camera may move (unlike `stitch`, which needs one standpoint) because a plane maps between photos by a homography.
Steps: matches of the pairs (`aliked-lightglue`) -> homography RANSAC per pair -> maximum spanning tree of the
inlier counts -> homographies chained to the reference photo -> global Levenberg-Marquardt of all homographies on
the symmetric transfer errors of every pair (Huber-robust; removes the drift of long chains when the photos also
overlap across the chain) -> exposure gains -> multi-band blending. Plain PyTorch, the code is our own.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks._core.small_linalg import linalg
from fastforks.matching.stitch import (  # the panorama's shared steps
    _best,
    _gaussian,
    _laplacian,
    _load,
    _pairs,
    _tree,
    _up,
    _verified,
    solve_gains,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
    from fastforks.matching._api import MatchingModel
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["Mosaic", "mosaic"]

_LM_MATCHES = 200  # inlier matches per pair in the refinement
_ITERATIONS = 50
_HUBER = 2.0  # pixels
_PARALLAX = 3.0  # median transfer error (pixels) above which the scene is reported as not planar
_ZOOM = 50.0  # a photo drawn more than this many times larger or smaller than the reference is dropped
_MAX_PIXELS = 64e6


@dataclass(frozen=True)
class Mosaic:
    """A mosaic of photos of a plane, in the reference photo's view (its pixels at the working size).

    Attributes:
        image: `[3, H, W]` float32 in `[0, 1]` on the matcher's device, 0 outside `mask`.
        mask: `[H, W]` bool, the pixels a photo covers.
        homographies: `[N, 3, 3]` float64 from each input photo's pixels (its original size) to mosaic pixels
            (`x_mosaic ~ H x`); NaN for photos left out.
        gains: `[N]` float64 exposure gains applied to the photos; NaN for photos left out.
        used: `[N]` bool, the photos in the mosaic.
        reference: Index of the photo whose view the mosaic keeps (straight lines on the plane stay straight in
            every view; the reference fixes the perspective).
        error: Median transfer error of the inlier matches after the refinement, in pixels of the working size:
            above about 3 the scene is not flat or the camera moved too much (parallax ghosts).
        seconds: Seconds per stage.
    """

    image: torch.Tensor
    mask: torch.Tensor
    homographies: torch.Tensor
    gains: torch.Tensor
    used: torch.Tensor
    reference: int
    error: float
    seconds: dict[str, float]

    __repr__ = short_repr


def mosaic(  # noqa: PLR0913 - the photos and the options
    images: Sequence[ImageLike] | str | Path,
    *,
    pairs: Sequence[tuple[int, int]] | None = None,
    reference: int | None = None,
    blend: Literal["multiband", "feather"] = "multiband",
    matcher: str | MatchingModel = "aliked-lightglue",
    max_size: int | None = 1600,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
) -> Mosaic:
    """Mosaic overlapping photos of a flat scene (wall, whiteboard, document, map, slide, flat ground from above).

    ```python
    out = matching.mosaic(["left.jpg", "middle.jpg", "right.jpg"])  # or a folder; any sizes
    out.image, out.mask  # [3, H, W] in [0, 1], [H, W] bool
    out.homographies, out.error  # photo -> mosaic pixels per photo; median transfer error (pixels)
    ```

    Args:
        images: The photos (paths, PIL, numpy HWC or torch CHW / BCHW; any sizes) or a folder of them.
        pairs: `(i, j)` index pairs to match; None: all pairs (`n (n - 1) / 2` matcher calls). For a long ordered
            sweep, e.g. `[(i, i + 1) for i in range(n - 1)]` plus pairs across rows.
        reference: Index of the photo whose view the mosaic keeps; None: the best connected one. For a slanted
            view of a wall, choose the most frontal photo (rectify it afterwards with `ScanDocument` / a known
            rectangle if needed).
        blend: `"multiband"` (seams hidden by a Laplacian pyramid) or `"feather"` (a weighted mean, faster).
        matcher: Matching model id or a loaded `MatchingModel`: sparse (keypoint matches) or dense (2000 sampled
            matches per pair).
        max_size: Longest side the photos are scaled down to first (None: full size); the mosaic has about the
            resolution of the scaled reference photo.
        mode: Backend of a matcher loaded from an id.
        device: Device of a matcher loaded from an id (default: the best available); the mosaic is made there.

    Returns:
        The `Mosaic`. Photos that share too little with the others, or that the plane would draw degenerate (a
        mirror, an extreme zoom), are left out with a `UserWarning`; a large `error` is warned about too.

    Raises:
        InputError: Fewer than two photos, no two photos overlapping enough, an unknown `blend`, a `reference` not
            in the mosaic or a mosaic over 64 megapixels (lower `max_size`).
    """
    from fastforks import matching  # noqa: PLC0415 - the task module imports this one

    if blend not in ("multiband", "feather"):
        msg = f"blend must be 'multiband' or 'feather', got {blend!r}"
        raise InputError(msg)
    t0 = time.perf_counter()
    match = matching.load(matcher, mode=mode, device=device) if isinstance(matcher, str) else matcher
    photos, scales = _load(images, match.device, max_size)
    n = len(photos)
    if reference is not None and (isinstance(reference, bool) or not -n <= int(reference) < n):
        msg = f"reference must index one of the {n} photos, got {reference!r}"
        raise InputError(msg)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)] if pairs is None else _pairs(pairs, n)
    t1 = time.perf_counter()
    edges = _verified(match, photos, pairs)
    used, order = _tree(n, edges)
    if int(used.sum()) < 2:  # noqa: PLR2004
        msg = f"no two of the {n} photos overlap enough for a mosaic (best pair: {_best(edges)} inliers)"
        raise InputError(msg)
    root = order[0][0] if reference is None else int(reference) % n
    if not used[root]:
        msg = f"photo {root} shares too little with the others to be the reference"
        raise InputError(msg)
    t2 = time.perf_counter()
    sizes = [(p.shape[-2], p.shape[-1]) for p in photos]
    homs = _chain(n, edges, order, root)
    edges = [e for e in edges if used[e[0]] and used[e[1]]]
    homs, error = _refine(homs, edges, used, root, sizes)
    used &= _sane(homs, sizes)
    if not used.all():
        left = ", ".join(str(i) for i in np.flatnonzero(~used))
        warnings.warn(
            f"photos {left} share too little with the others (or would be drawn degenerate) and are left out",
            UserWarning,
            stacklevel=2,
        )
    if error > _PARALLAX:
        warnings.warn(
            f"the photos fit one plane only to {error:.1f} pixels (median): the scene is not flat or the camera "
            "moved too much for its depth (expect ghosts; for photos from one standpoint use stitch)",
            UserWarning,
            stacklevel=2,
        )
    t3 = time.perf_counter()
    offset, size = _canvas(homs, sizes, used)
    homs = [None if h is None else offset @ h for h in homs]
    gains, image, mask = _render(photos, homs, used, size, blend)
    if match.device.type == "cuda":
        torch.cuda.synchronize(match.device)
    t4 = time.perf_counter()
    out = np.full((n, 3, 3), np.nan)
    g_all = np.full(n, np.nan)
    for k, i in enumerate(np.flatnonzero(used)):
        s = scales[i]
        to_work = np.array([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1]])
        h = homs[i] @ to_work
        out[i] = h / h[2, 2]
        g_all[i] = gains[k]
    seconds = {"load": t1 - t0, "match": t2 - t1, "adjust": t3 - t2, "render": t4 - t3}
    return Mosaic(
        image, mask, torch.from_numpy(out), torch.from_numpy(g_all), torch.from_numpy(used), root, error, seconds
    )


def _chain(n: int, edges: list, order: list[tuple[int, int, int]], root: int) -> list[np.ndarray | None]:
    """Photo -> reference pixel homographies along the spanning tree (BFS from `root`)."""
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    for _, _, k in order[1:]:
        i, j = edges[k][:2]
        adj[i].append(k)
        adj[j].append(k)
    homs: list[np.ndarray | None] = [None] * n
    homs[root] = np.eye(3)
    queue = [root]
    while queue:
        a = queue.pop(0)
        for k in adj[a]:
            i, j, h = edges[k][:3]  # x_j ~ h x_i
            b, step = (j, np.linalg.inv(h)) if i == a else (i, h)  # b -> a
            if homs[b] is None:
                m = homs[a] @ step
                homs[b] = m / m[2, 2]
                queue.append(b)
    return homs


def _refine(  # noqa: C901, PLR0915 - one LM loop
    homs: list[np.ndarray | None], edges: list, used: np.ndarray, root: int, sizes: list
) -> tuple[list[np.ndarray | None], float]:
    """Levenberg-Marquardt of the photo -> reference homographies: matched points meet in the reference's view.

    8 parameters per photo (the reference fixed), a Huber cost over up to `_LM_MATCHES` inliers per pair, in
    normalised pixels.
    """
    if not edges:
        return homs, 0.0
    scale = float(np.median([max(s) for s in sizes]))
    norm = [
        np.array([[1 / scale, 0, -(w - 1) / 2 / scale], [0, 1 / scale, -(h - 1) / 2 / scale], [0, 0, 1]])
        for h, w in sizes
    ]
    rng = np.random.default_rng(0)
    m = min(_LM_MATCHES, max(len(e[3]) for e in edges))
    ii, jj = torch.tensor([e[0] for e in edges]), torch.tensor([e[1] for e in edges])
    a = torch.zeros(len(edges), m, 2, dtype=torch.float64)
    b = torch.zeros_like(a)
    w = torch.zeros(len(edges), m, dtype=torch.float64)
    for k, (i, j, _, pa, pb) in enumerate(edges):
        keep = rng.choice(len(pa), m, replace=False) if len(pa) > m else np.arange(len(pa))
        a[k, : len(keep)] = torch.from_numpy(_apply(norm[i], pa[keep]))
        b[k, : len(keep)] = torch.from_numpy(_apply(norm[j], pb[keep]))
        w[k, : len(keep)] = 1
    params = torch.zeros(len(homs), 8, dtype=torch.float64)
    for i, h in enumerate(homs):
        if h is not None:
            g = norm[root] @ h @ np.linalg.inv(norm[i])
            params[i] = torch.from_numpy((g / g[2, 2]).reshape(-1)[:8])
    free = torch.from_numpy(used).clone()
    free[root] = False
    cols = torch.arange(len(homs) * 8).view(-1, 8)[free].flatten()

    def residuals(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # [E, M, 2] reference pixels, [E, M, 2, 16]
        ui, ji = _lift(p[ii], a)
        uj, jj_ = _lift(p[jj], b)
        return (ui - uj) * scale, torch.cat((ji, -jj_), -1) * scale

    def cost(r: torch.Tensor) -> tuple[float, torch.Tensor]:
        e = r.norm(dim=-1)  # [E, M]
        big = e > _HUBER
        c = torch.where(big, 2 * _HUBER * e - _HUBER**2, e**2) * w
        return float(c.sum()), torch.where(big, _HUBER / e.clamp_min(1e-12), 1.0) * w

    r, jac = residuals(params)
    current, lam = cost(r)[0], 1e-3
    for _ in range(_ITERATIONS):
        wf = cost(r)[1].repeat_interleave(2, -1)  # [E, 2M]
        jf, rf = jac.flatten(1, 2), r.flatten(1)  # [E, 2M, 16], [E, 2M]
        blocks = torch.einsum("emk,em,eml->ekl", jf, wf, jf)  # [E, 16, 16]
        grads = torch.einsum("emk,em,em->ek", jf, wf, rf)  # [E, 16]
        idx = torch.cat((ii[:, None] * 8 + torch.arange(8), jj[:, None] * 8 + torch.arange(8)), 1)  # [E, 16]
        big = torch.zeros(len(homs) * 8, len(homs) * 8, dtype=torch.float64)
        big.index_put_(
            (idx[:, :, None].expand(-1, -1, 16), idx[:, None, :].expand(-1, 16, -1)), blocks, accumulate=True
        )
        g = torch.zeros(len(homs) * 8, dtype=torch.float64).index_add_(0, idx.flatten(), grads.flatten())
        sub, gs = big[cols][:, cols], g[cols]
        while lam < 1e8:  # noqa: PLR2004
            damp = sub + lam * torch.diag(sub.diagonal() + 1e-12 * sub.diagonal().max())
            step = torch.zeros(len(homs) * 8, dtype=torch.float64)
            step[cols] = -linalg.solve(damp, gs)
            trial = params + step.view(-1, 8)
            rt, jt = residuals(trial)
            new = cost(rt)[0] if torch.isfinite(rt).all() else math.inf
            if new < current:
                break
            lam *= 4
        else:
            break
        done = (current - new) < 1e-10 * current
        params, r, jac, current, lam = trial, rt, jt, new, max(lam / 3, 1e-9)
        if done:
            break
    out: list[np.ndarray | None] = [None] * len(homs)
    for i in np.flatnonzero(used):
        g = torch.cat((params[i], torch.ones(1, dtype=torch.float64))).view(3, 3).numpy()
        h = np.linalg.inv(norm[root]) @ g @ norm[i]
        out[i] = h / h[2, 2]
    e = r.norm(dim=-1)[w > 0]
    return out, float(e.median()) if e.numel() else 0.0


def _lift(p: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Points `x` `[E, M, 2]` mapped by the homographies `p` `[E, 8]` (`h22 = 1`), and the Jacobian `[E, M, 2, 8]`."""
    g = torch.cat((p, torch.ones_like(p[:, :1])), 1).view(-1, 3, 3)
    y = x @ g[:, :, :2].transpose(1, 2) + g[:, None, :, 2]  # [E, M, 3]
    z = y[..., 2]
    u = y[..., :2] / z[..., None]
    x0, x1 = x[..., 0], x[..., 1]
    one, zero = torch.ones_like(x0), torch.zeros_like(x0)
    du = torch.stack((x0, x1, one, zero, zero, zero, -u[..., 0] * x0, -u[..., 0] * x1), -1)
    dv = torch.stack((zero, zero, zero, x0, x1, one, -u[..., 1] * x0, -u[..., 1] * x1), -1)
    return u, torch.stack((du, dv), -2) / z[..., None, None]


def _apply(h: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = x @ h[:, :2].T + h[:, 2]
    return y[:, :2] / y[:, 2:]


def _corners(size: tuple[int, int]) -> np.ndarray:
    h, w = size
    return np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])


def _sane(homs: list[np.ndarray | None], sizes: list) -> np.ndarray:
    """The photos the homography draws as a convex quadrilateral, unmirrored, in front of the camera and not zoomed.

    A wrong fit can put the horizon inside a photo or shrink it to a sliver.
    """
    ok = np.zeros(len(homs), dtype=bool)
    for i, h in enumerate(homs):
        if h is None or not np.isfinite(h).all():
            continue
        c = _corners(sizes[i])
        depth = c @ h[2, :2] + h[2, 2]
        if (depth <= 0).any():
            continue
        q = _apply(h, c)
        edges = np.roll(q, -1, 0) - q
        cross = edges[:, 0] * np.roll(edges, -1, 0)[:, 1] - edges[:, 1] * np.roll(edges, -1, 0)[:, 0]
        area = 0.5 * float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
        ok[i] = bool((cross > 0).all()) and 1 / _ZOOM < area / (sizes[i][0] * sizes[i][1]) < _ZOOM
    return ok


def _canvas(homs: list, sizes: list, used: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """The shift that puts every used photo at non-negative mosaic pixels, and the mosaic size `(H, W)`."""
    pts = np.concatenate([_apply(homs[i], _corners(sizes[i])) for i in np.flatnonzero(used)])
    lo, hi = np.floor(pts.min(0) + 0.5), np.ceil(pts.max(0) - 0.5)
    w, h = int(hi[0] - lo[0]) + 1, int(hi[1] - lo[1]) + 1
    if w * h > _MAX_PIXELS:
        msg = f"the mosaic would be {w}x{h} pixels (over 64 MP): lower max_size or check the photos are of one plane"
        raise InputError(msg)
    return np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]]), (h, w)


def _region(h: np.ndarray, size: tuple[int, int], canvas: tuple[int, int], margin: int) -> tuple[slice, slice]:
    q = _apply(h, _corners(size))
    r0, c0 = (max(0, math.floor(v) - margin) for v in q.min(0)[::-1])
    r1 = min(canvas[0], math.ceil(q[:, 1].max()) + margin + 1)
    c1 = min(canvas[1], math.ceil(q[:, 0].max()) + margin + 1)
    return slice(r0, max(r0, r1)), slice(c0, max(c0, c1))


def _sample(
    photo: torch.Tensor, h: np.ndarray, rows: slice, cols: slice, step: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """The photo at mosaic pixels `rows` x `cols` (times `step`): values `[3, h, w]` and the feather weight.

    The values repeat the photo's edge outside it; the weight `[h, w]` is 1 at its centre, 0 at and outside the border.
    """
    from fastforks.stereo.geometry.homography import grid_of  # noqa: PLC0415

    inv = np.linalg.inv(h) @ np.array([[step, 0, cols.start * step], [0, step, rows.start * step], [0, 0, 1]])
    out = (rows.stop - rows.start, cols.stop - cols.start)
    grid = grid_of(torch.from_numpy(inv), out, (photo.shape[-2], photo.shape[-1]), photo.device)[0]
    x, y = (grid[..., 0] + 1) / 2, (grid[..., 1] + 1) / 2  # 0 and 1 at the outer borders
    weight = ((1 - (2 * x - 1).abs()).clamp_min(0) * (1 - (2 * y - 1).abs()).clamp_min(0)).nan_to_num(0)
    values = tf.grid_sample(
        photo[None], grid[None].nan_to_num(-2), mode="bilinear", padding_mode="border", align_corners=False
    )[0]
    return values, weight


def _render(
    photos: list[torch.Tensor], homs: list, used: np.ndarray, size: tuple[int, int], blend: str
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    dev = photos[0].device
    ids = [int(i) for i in np.flatnonzero(used)]
    # gains on a <= 1 MP preview of the mosaic
    q = min(1.0, math.sqrt(1e6 / (size[0] * size[1])))
    small = (max(1, math.floor(size[0] * q)), max(1, math.floor(size[1] * q)))
    valid, value = [], []
    for i in ids:
        vals, weight = _sample(photos[i], homs[i], slice(0, small[0]), slice(0, small[1]), 1 / q)
        valid.append((weight > 0).reshape(-1))
        value.append(vals.norm(dim=0).reshape(-1))
    gains = solve_gains(torch.stack(valid), torch.stack(value))
    if blend == "feather":
        num = torch.zeros(3, *size, device=dev)
        den = torch.zeros(size, device=dev)
        for k, i in enumerate(ids):
            rows, cols = _region(homs[i], (photos[i].shape[-2], photos[i].shape[-1]), size, 1)
            vals, weight = _sample(photos[i], homs[i], rows, cols)
            num[:, rows, cols] += vals * weight * float(gains[k])
            den[rows, cols] += weight
        mask = den > 0
        return gains, (num / den.clamp_min(1e-12)).clamp(0, 1) * mask, mask
    bands = max(1, min(7, math.ceil(math.log2(max(0.05 * math.sqrt(size[0] * size[1]), 2))) - 1))
    step = 2**bands
    padded = (-(-size[0] // step) * step, -(-size[1] // step) * step)
    best = torch.zeros(padded, device=dev)
    owner = torch.full(padded, -1, dtype=torch.long, device=dev)
    regions = []
    for k, i in enumerate(ids):
        rows, cols = _region(homs[i], (photos[i].shape[-2], photos[i].shape[-1]), padded, 8 * step)
        regions.append((rows, cols))
        weight = _sample(photos[i], homs[i], rows, cols)[1]
        sub = best[rows, cols]
        win = weight > sub
        best[rows, cols] = torch.where(win, weight, sub)
        owner[rows, cols] = torch.where(win, k, owner[rows, cols])
    num = [torch.zeros(1, 3, padded[0] >> s, padded[1] >> s, device=dev) for s in range(bands + 1)]
    den = [torch.zeros(1, 1, padded[0] >> s, padded[1] >> s, device=dev) for s in range(bands + 1)]
    for k, i in enumerate(ids):
        rows, cols = regions[k]
        image = torch.zeros(1, 3, *padded, device=dev)
        image[0, :, rows, cols] = _sample(photos[i], homs[i], rows, cols)[0] * float(gains[k])
        lap = _laplacian(image, bands, False)  # noqa: FBT003
        seam = _gaussian((owner == k).float()[None, None], bands, False)  # noqa: FBT003
        for s in range(bands + 1):
            num[s] += lap[s] * seam[s]
            den[s] += seam[s]
    out = num[bands] / den[bands].clamp_min(1e-8)
    for s in range(bands - 1, -1, -1):
        out = _up(out, False) + num[s] / den[s].clamp_min(1e-8)  # noqa: FBT003
    h, w = size
    mask = best[:h, :w] > 0
    return gains, out[0, :, :h, :w].clamp(0, 1) * mask, mask
