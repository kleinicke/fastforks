"""Panorama stitching: photos taken from one standpoint (the camera turned, not moved) -> one panorama.

Steps: matches of every pair (`aliked-lightglue`) -> homography RANSAC per pair -> maximum spanning tree of the
inlier counts (the largest connected set of photos is used) -> rotation-only bundle adjustment (per photo a rotation
and a focal length; Levenberg-Marquardt on the ray differences, Huber-robust) -> horizon straightening -> spherical,
cylindrical or planar projection -> exposure gains (Brown and Lowe's least squares) -> multi-band blending (Laplacian
pyramid with seams where each photo is the most central) or feathering. The steps follow OpenCV's `Stitcher`
(Apache-2.0) and Brown and Lowe, "Automatic Panoramic Image Stitching using Invariant Features" (IJCV 2007); the code
is our own, plain PyTorch on the matcher's device (the bundle adjustment on the CPU).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.image import to_rgb_batches
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks._core.small_linalg import linalg
from fastforks.matching.homography import estimate_homography

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
    from fastforks.matching._api import MatchingModel
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["Panorama", "stitch"]

Projection = Literal["auto", "spherical", "cylindrical", "planar"]
Blend = Literal["multiband", "feather"]

_MIN_INLIERS = 15  # homography inliers a pair needs, and more than 8 + 0.3 of its matches (OpenCV's confidence > 1)
_THRESHOLD = 3.0  # RANSAC inlier threshold, pixels of the working size
_BA_MATCHES = 200  # inlier matches per pair in the bundle adjustment
_BA_ITERATIONS = 50
_HUBER = 2.0  # pixels: residuals above it count linearly
_FOCAL = 0.85  # focal length / longest side when no pair gives one (a typical field of view)
_PLANAR = math.radians(50)  # "auto": planar if every photo lies within this angle of the panorama centre
_CYLINDER = math.radians(50)  # "auto": cylindrical if every photo lies within this latitude, else spherical
_FRONT = 0.1  # planar: every photo border direction must have z > 0.1 (within 84 degrees of the centre)
_EDGE = 64  # samples per photo edge for its footprint
_MAX_PIXELS = 64e6
_PREVIEW = 1e6  # pixels of the canvas the gains are computed on
_GAIN_NOISE = (255 / 10) ** 2  # OpenCV's GainCompensator: intensity noise sigma 10 / 255 ...
_GAIN_PRIOR = 1 / 0.1**2  # ... and a gain prior of 1 with sigma 0.1
_KERNEL = (1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16)


@dataclass(frozen=True)
class Panorama:
    """A stitched panorama and the cameras it was made from.

    Panorama pixel (column `c`, row `r`) is the direction with the projection coordinates
    `(u, v) = ((origin[0] + c) / scale, (origin[1] + r) / scale)`: spherical: longitude `u` and latitude `v` in
    radians; cylindrical: longitude `u` and height `v` on the unit cylinder; planar: the point `(u, v, 1)`. The world
    frame has x right, y down (vertical after the horizon straightening) and z forward (the mean view direction).

    Attributes:
        image: `[3, H, W]` float32 in `[0, 1]` on the matcher's device, 0 outside `mask`.
        mask: `[H, W]` bool, the pixels a photo covers.
        rotations: `[N, 3, 3]` float64 world -> camera rotation of every input photo (`x_cam = R d_world`, camera x
            right, y down, z forward); NaN for photos left out.
        focals: `[N]` float64 focal lengths in pixels of each input photo (principal point at its centre); NaN for
            photos left out.
        gains: `[N]` float64 exposure gains applied to the photos; NaN for photos left out.
        used: `[N]` bool, the photos in the panorama.
        projection: `"spherical"`, `"cylindrical"` or `"planar"`.
        scale: Panorama pixels per radian (planar: the focal length of the projection plane in pixels).
        origin: `(u, v)` times `scale` of pixel `(0, 0)`.
    """

    image: torch.Tensor
    mask: torch.Tensor
    rotations: torch.Tensor
    focals: torch.Tensor
    gains: torch.Tensor
    used: torch.Tensor
    projection: str
    scale: float
    origin: tuple[float, float]

    __repr__ = short_repr


@dataclass(frozen=True)
class _Canvas:
    projection: str
    scale: float
    origin: tuple[float, float]
    size: tuple[int, int]  # (H, W)
    wrap: bool  # spans 360 degrees: column W - 1 neighbours column 0


def stitch(  # noqa: PLR0913 - the photos and the options
    images: Sequence[ImageLike] | str | Path,
    *,
    pairs: Sequence[tuple[int, int]] | None = None,
    projection: Projection = "auto",
    blend: Blend = "multiband",
    focal: float | None = None,
    matcher: str | MatchingModel = "aliked-lightglue",
    max_size: int | None = 1600,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
) -> Panorama:
    """Stitch photos taken from one standpoint into a panorama.

    The camera may turn freely (rows of photos, a full circle, up and down) but should not move: a moved camera
    gives parallax, which no projection removes (ghosts at the seams; scans of flat documents or walls are not
    supported yet). Photos that share too little with the others are left out with a warning.

    ```python
    pano = matching.stitch(["a.jpg", "b.jpg", "c.jpg"])  # or a folder
    pano.image, pano.mask  # [3, H, W] in [0, 1], [H, W] bool
    pano.used, pano.focals, pano.rotations  # the photos in it, their focal lengths and rotations
    ```

    Args:
        images: The photos (paths, PIL, numpy HWC or torch CHW / BCHW; any sizes) or a folder of them.
        pairs: `(i, j)` index pairs to match; None: all pairs (`n (n - 1) / 2` matcher calls). For a long ordered
            sequence, e.g. `[(i, i + 1) for i in range(n - 1)]` plus `(n - 1, 0)` for a full circle.
        projection: `"spherical"`, `"cylindrical"` (vertical lines stay straight; wide horizontal panoramas),
            `"planar"` (straight lines stay straight; less than about 140 degrees) or `"auto"`: planar within 50
            degrees of the centre, cylindrical within 50 degrees of the horizon, else spherical.
        blend: `"multiband"` (seams hidden by a Laplacian pyramid, OpenCV's default) or `"feather"` (a weighted
            mean, faster, blurs where the photos disagree).
        focal: Focal length in pixels of the photos (all from one camera, before `max_size`): kept fixed. None:
            estimated from the homographies and the bundle adjustment.
        matcher: Matching model id or a loaded `MatchingModel`: sparse (keypoint matches) or dense (2000 sampled
            matches per pair).
        max_size: Longest side the photos are scaled down to first (None: full size); the panorama has about the
            resolution of the scaled photos.
        mode: Backend of a matcher loaded from an id.
        device: Device of a matcher loaded from an id (default: the best available); the panorama is made there.

    Returns:
        The `Panorama`.

    Raises:
        InputError: Fewer than two photos, no two photos overlapping enough, an unknown projection or blend, a
            planar projection wider than about 170 degrees or a panorama over 64 megapixels (lower `max_size`).
    """
    from fastforks import matching  # noqa: PLC0415 - the task module imports this one

    if projection not in ("auto", "spherical", "cylindrical", "planar"):
        msg = f"projection must be 'auto', 'spherical', 'cylindrical' or 'planar', got {projection!r}"
        raise InputError(msg)
    if blend not in ("multiband", "feather"):
        msg = f"blend must be 'multiband' or 'feather', got {blend!r}"
        raise InputError(msg)
    if focal is not None and not (focal > 0 and math.isfinite(focal)):
        msg = f"focal must be a positive length in pixels, got {focal}"
        raise InputError(msg)
    match = matching.load(matcher, mode=mode, device=device) if isinstance(matcher, str) else matcher
    photos, scales = _load(images, match.device, max_size)
    n = len(photos)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)] if pairs is None else _pairs(pairs, n)
    edges = _verified(match, photos, pairs)
    used, order = _tree(n, edges)
    if int(used.sum()) < 2:  # noqa: PLR2004
        msg = f"no two of the {n} photos overlap enough to be stitched (best pair: {_best(edges)} inliers)"
        raise InputError(msg)
    if not used.all():
        left = ", ".join(str(i) for i in np.flatnonzero(~used))
        warnings.warn(f"photos {left} share too little with the others and are left out", UserWarning, stacklevel=2)
    sizes = [tuple(p.shape[-2:]) for p in photos]
    f0 = _initial_focal(edges, used, sizes) if focal is None else [focal * s for s in scales]  # ty: ignore[invalid-argument-type]
    rots = _chain(edges, order, sizes, f0)
    free = torch.from_numpy(used)[:, None].repeat(1, 4)
    free[order[0][0], :3] = False  # the gauge: the first photo's rotation
    free[:, 3] &= focal is None
    rots, focals = _adjust(_Rays([e for e in edges if used[e[0]]], sizes, f0), rots, f0, free)
    rots = _straighten(rots, used)
    cams = [(photos[i], focals[i], torch.from_numpy(rots[i]).float().to(match.device)) for i in np.flatnonzero(used)]
    bands = 0
    canvas = _canvas(cams, projection, bands)
    if blend == "multiband":
        bands = max(1, min(7, math.ceil(math.log2(max(0.05 * math.sqrt(math.prod(canvas.size)), 2))) - 1))
        canvas = _canvas(cams, canvas.projection, bands)
    gains = _gains(cams, canvas)
    image, mask = _multiband(cams, gains, canvas, bands) if blend == "multiband" else _feather(cams, gains, canvas)
    full = np.full(n, np.nan)
    rot_all = np.full((n, 3, 3), np.nan)
    rot_all[used] = rots[used]
    f_all, g_all = full.copy(), full.copy()
    f_all[used] = [f / scales[i] for i, f in enumerate(focals) if used[i]]
    g_all[used] = gains
    return Panorama(
        image,
        mask,
        torch.from_numpy(rot_all),
        torch.from_numpy(f_all),
        torch.from_numpy(g_all),
        torch.from_numpy(used),
        canvas.projection,
        canvas.scale,
        canvas.origin,
    )


def _load(
    images: Sequence[ImageLike] | str | Path, device: torch.device, max_size: int | None
) -> tuple[list[torch.Tensor], list[float]]:
    """The photos `[3, h, w]` on the device, scaled to `max_size`, and their scales (working / photo size)."""
    if isinstance(images, (str, Path)) and Path(images).is_dir():
        from fastforks.matching.sfm import IMAGE_SUFFIXES  # noqa: PLC0415 - heavy module, only for folders

        root = Path(images)
        images = sorted(str(p) for p in root.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
        if not images:
            msg = f"no images ({', '.join(IMAGE_SUFFIXES)}) in {root}"
            raise InputError(msg)
    elif isinstance(images, (str, Path)):
        msg = f"images must be a list of photos or a folder, got the path {images}"
        raise InputError(msg)
    batches = images if isinstance(images, torch.Tensor) and images.dim() == 4 else list(images)  # noqa: PLR2004
    photos = [t for b in to_rgb_batches(batches if isinstance(batches, list) else [batches], device) for t in b]
    if len(photos) < 2:  # noqa: PLR2004
        msg = f"a panorama needs at least 2 photos, got {len(photos)}"
        raise InputError(msg)
    out, scales = [], []
    for p in photos:
        h, w = p.shape[-2:]
        s = 1.0 if max_size is None else min(1.0, max_size / max(h, w))
        if s < 1:
            size = (round(h * s), round(w * s))
            p = tf.interpolate(p[None], size=size, mode="bilinear", antialias=True, align_corners=False)[0]  # noqa: PLW2901
            s = size[1] / w
        out.append(p.clamp(0, 1))
        scales.append(s)
    return out, scales


def _pairs(pairs: Sequence[tuple[int, int]], n: int) -> list[tuple[int, int]]:
    out = []
    for p in pairs:
        i, j = (int(x) for x in p)
        if not (0 <= i < n and 0 <= j < n) or i == j:
            msg = f"pairs must index two different photos of the {n}, got {tuple(p)}"
            raise InputError(msg)
        out.append((i, j))
    return out


def _verified(
    match: MatchingModel, photos: list[torch.Tensor], pairs: list[tuple[int, int]]
) -> list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
    """Pairs whose homography RANSAC passes: `(i, j, H, p_i, p_j)`, `x_j ~ H x_i`, the inlier pixels float64."""
    from fastforks.matching._api import SparseMatchingResult  # noqa: PLC0415

    found = []
    for (i, j), r in zip(pairs, match.match_pairs(photos, pairs), strict=True):
        p1, p2 = r.matches() if isinstance(r, SparseMatchingResult) else r.matches(2000)
        if len(p1) >= _MIN_INLIERS:
            found.append((i, j, p1.float(), p2.float()))
    if not found:
        return []
    m = max(len(p1) for *_, p1, _ in found)
    dev = found[0][2].device
    pts = torch.zeros(2, len(found), m, 2, device=dev)
    mask = torch.zeros(len(found), m, dtype=torch.bool, device=dev)
    for k, (*_, p1, p2) in enumerate(found):
        pts[0, k, : len(p1)], pts[1, k, : len(p1)] = p1, p2
        mask[k, : len(p1)] = True
    h = estimate_homography(pts[0], pts[1], threshold=_THRESHOLD, mask=mask)
    counts = h.inliers.sum(1).cpu()
    out = []
    for k, (i, j, p1, _) in enumerate(found):
        c = int(counts[k])
        if bool(h.ok[k]) and c >= max(_MIN_INLIERS, 8 + 0.3 * len(p1)):
            keep = h.inliers[k]
            a, b = (pts[s, k][keep].cpu().double().numpy() for s in (0, 1))
            out.append((i, j, h.H[k].cpu().double().numpy(), a, b))
    return out


def _best(edges: list) -> int:
    return max((len(e[3]) for e in edges), default=0)


def _tree(n: int, edges: list) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Maximum spanning tree of the inlier counts: the photos of its largest component and the edges in BFS order.

    The order starts at the photo with the most inliers; each entry is `(parent, child, edge index)`.
    """
    parent = list(range(n))

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tree: dict[int, list[tuple[int, int]]] = {i: [] for i in range(n)}
    for k in sorted(range(len(edges)), key=lambda k: -len(edges[k][3])):
        i, j = edges[k][:2]
        if root(i) != root(j):
            parent[root(i)] = root(j)
            tree[i].append((j, k))
            tree[j].append((i, k))
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    members = max(groups.values(), key=len)
    used = np.zeros(n, dtype=bool)
    used[members] = True
    weight = np.zeros(n)
    for i, j, _, a, _ in edges:
        weight[[i, j]] += len(a)
    start = max(members, key=lambda i: weight[i])
    order, seen, queue = [], {start}, [start]
    while queue:
        a = queue.pop(0)
        for b, k in tree[a]:
            if b not in seen:
                seen.add(b)
                order.append((a, b, k))
                queue.append(b)
    return used, [(start, start, -1), *order]


def _intrinsics(f: float, size: tuple[int, int]) -> np.ndarray:
    h, w = size
    return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])


def _initial_focal(edges: list, used: np.ndarray, sizes: list[tuple[int, int]]) -> list[float]:
    """One focal length for all photos: the median over the pairs of `sqrt(f_i f_j)` from their homographies.

    For `H = K_j R K_i^-1` (centred pixels) the columns and rows of `K_j^-1 H K_i` are orthogonal and of equal
    length, which gives `f_j` and `f_i` (OpenCV's `focalsFromHomography`).
    """
    found = []
    for i, j, hom, _, _ in edges:
        if not used[i]:
            continue
        ci, cj = (np.array([[1, 0, -(w - 1) / 2], [0, 1, -(h - 1) / 2], [0, 0, 1]]) for h, w in (sizes[i], sizes[j]))
        h0, h1, h2, h3, h4, h5, h6, h7, _ = (cj @ hom @ np.linalg.inv(ci)).ravel()
        fi = _focal_from(-h2 * h5, h0 * h3 + h1 * h4, h5**2 - h2**2, h0**2 + h1**2 - h3**2 - h4**2)  # rows of R
        fj = _focal_from(-(h0 * h1 + h3 * h4), h6 * h7, h0**2 + h3**2 - h1**2 - h4**2, h7**2 - h6**2)  # columns
        if fi and fj:
            found.append(math.sqrt(fi * fj))
    f = float(np.median(found)) if found else _FOCAL * float(np.median([max(s) for s in sizes]))
    return [f] * len(sizes)


def _focal_from(n1: float, d1: float, n2: float, d2: float) -> float | None:
    """`sqrt` of the two candidate squared focals `n1 / d1`, `n2 / d2`: the better conditioned one if both are > 0."""
    v1 = n1 / d1 if d1 else -1.0
    v2 = n2 / d2 if d2 else -1.0
    if v1 > 0 and v2 > 0:
        return math.sqrt(v1 if abs(d1) > abs(d2) else v2)
    if max(v1, v2) > 0:
        return math.sqrt(max(v1, v2))
    return None


def _orthonormal(m: np.ndarray) -> np.ndarray:
    m = m if np.linalg.det(m) > 0 else -m
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    return r if np.linalg.det(r) > 0 else u @ np.diag([1, 1, -1]) @ vt


def _chain(edges: list, order: list[tuple[int, int, int]], sizes: list, f0: list[float]) -> np.ndarray:
    """World -> camera rotations from the homographies along the tree (world = the first photo's camera)."""
    rots = np.tile(np.eye(3), (len(sizes), 1, 1))
    for a, b, k in order[1:]:
        i, j, hom = edges[k][:3]
        m = np.linalg.inv(_intrinsics(f0[j], sizes[j])) @ hom @ _intrinsics(f0[i], sizes[i])  # R_j R_i^T
        rel = _orthonormal(m) if (i, j) == (a, b) else _orthonormal(m).T
        rots[b] = rel @ rots[a]
    return rots


class _Rays:
    """The bundle adjustment's residuals: `(d_i - d_j) f` of up to `_BA_MATCHES` inlier matches per pair.

    `d = normalize(R^T K^-1 x)` is the world ray of a pixel and `f` the median initial focal length (OpenCV's
    `BundleAdjusterRay`); the parameters of a photo are a rotation increment (`R <- (I + [w]x) R`, evaluated at 0)
    and the change of its log focal length.
    """

    def __init__(self, edges: list, sizes: list, f0: list[float]) -> None:
        rng = np.random.default_rng(0)
        rows = []
        for i, j, _, a, b in edges:
            keep = rng.choice(len(a), _BA_MATCHES, replace=False) if len(a) > _BA_MATCHES else np.arange(len(a))
            rows.append((np.full(len(keep), i), np.full(len(keep), j), a[keep], b[keep]))
        self.ii, self.jj, self.xi, self.xj = (torch.from_numpy(np.concatenate(c)) for c in zip(*rows, strict=True))
        self.centre = torch.tensor([[(w - 1) / 2, (h - 1) / 2] for h, w in sizes], dtype=torch.float64)
        self.n, self.mult = len(sizes), float(np.median(f0))

    def __call__(self, rot: torch.Tensor, logf: torch.Tensor) -> torch.Tensor:
        """The `[M, 3]` residuals."""
        return (self._ray(rot, logf, 0)[0] - self._ray(rot, logf, 1)[0]) * self.mult

    def _ray(self, rot: torch.Tensor, logf: torch.Tensor, side: int) -> tuple[torch.Tensor, torch.Tensor]:
        """World rays `[M, 3]` of the first (`side` 0) or second photo's matches and their Jacobians `[M, 3, 4]`.

        With `u = ((x - c) / f, 1)`, `e = R^T (I + [w]x)^T u`, `d = e / |e|` at `w = 0`: `de/dw = R^T [u]x`,
        `de/dlog f = R^T (-(x - c) / f, 0)` and `dd/de = (I - d d^T) / |e|`.
        """
        idx, x = (self.ii, self.xi) if side == 0 else (self.jj, self.xj)
        r = rot[idx]
        xy = (x - self.centre[idx]) / torch.exp(logf[idx])[:, None]
        u = torch.cat((xy, torch.ones_like(xy[:, :1])), 1)
        e = (r.mT @ u[:, :, None])[..., 0]
        norm = e.norm(dim=1, keepdim=True)
        d = e / norm
        de = r.mT @ torch.cat((_skew(u), torch.cat((-xy, torch.zeros_like(u[:, :1])), 1)[:, :, None]), 2)
        proj = (torch.eye(3, dtype=d.dtype) - d[:, :, None] * d[:, None, :]) / norm[:, :, None]
        return d, proj @ de

    def normal(self, rot: torch.Tensor, logf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The Gauss-Newton system `J^T W J`, `J^T W r` (`[4N, 4N]`, `[4N]`) with the Huber IRLS weights `W`."""
        n, ii, jj = self.n, self.ii, self.jj
        (di, jac_i), (dj, jac_j) = self._ray(rot, logf, 0), self._ray(rot, logf, 1)
        r = (di - dj) * self.mult
        jac_i, jac_j = jac_i * self.mult, jac_j * -self.mult
        w = _huber(r)[1]
        a = torch.zeros(n * n, 4, 4, dtype=torch.float64)
        g = torch.zeros(n, 4, dtype=torch.float64)
        sides = ((ii, jac_i), (jj, jac_j))
        for p, jp in sides:
            g.index_add_(0, p, torch.einsum("mak,ma,m->mk", jp, r, w))
            for q, jq in sides:
                a.index_add_(0, p * n + q, torch.einsum("mak,mal,m->mkl", jp, jq, w))
        return a.view(n, n, 4, 4).permute(0, 2, 1, 3).reshape(4 * n, 4 * n), g.reshape(-1)


def _adjust(rays: _Rays, rots: np.ndarray, f0: list[float], free: torch.Tensor) -> tuple[np.ndarray, list[float]]:
    """Levenberg-Marquardt on the Huber cost of `rays` over the `free` `[N, 4]` parameters."""
    state = (torch.from_numpy(rots), torch.tensor(np.log(f0), dtype=torch.float64))
    keep = free.reshape(-1)
    cost, lam = _huber(rays(*state))[0], 1e-3
    for _ in range(_BA_ITERATIONS):
        a, g = rays.normal(*state)
        a, g = a[keep][:, keep], g[keep]
        while lam < 1e8:  # noqa: PLR2004
            step = torch.zeros(4 * rays.n, dtype=torch.float64)
            step[keep] = -linalg.solve(a + lam * torch.diag(a.diagonal() + 1e-12 * a.diagonal().max()), g)
            step = step.view(-1, 4)
            trial = (_rodrigues(step[:, :3]) @ state[0], state[1] + step[:, 3])
            new = _huber(rays(*trial))[0]
            if new < cost:
                break
            lam *= 4
        else:
            break
        done = (cost - new) < 1e-10 * cost
        state, cost, lam = trial, new, max(lam / 3, 1e-9)
        if done:
            break
    return state[0].numpy(), torch.exp(state[1]).tolist()


def _huber(r: torch.Tensor) -> tuple[float, torch.Tensor]:
    """Huber cost of the `[M, 3]` residual vectors and their IRLS weights."""
    e = r.norm(dim=1)
    big = e > _HUBER
    cost = torch.where(big, 2 * _HUBER * e - _HUBER**2, e**2).sum()
    return float(cost), torch.where(big, _HUBER / e.clamp_min(1e-12), torch.ones_like(e))


def _skew(w: torch.Tensor) -> torch.Tensor:
    """`[N, 3, 3]` cross-product matrices `[w]x` (`[w]x v = w x v`) of `[N, 3]` vectors."""
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((torch.stack((o, -z, y), -1), torch.stack((z, o, -x), -1), torch.stack((-y, x, o), -1)), -2)


def _rodrigues(w: torch.Tensor) -> torch.Tensor:
    """`[N, 3, 3]` rotations `exp([w]x)` of the rotation vectors `[N, 3]`."""
    theta = w.norm(dim=1)[:, None, None]
    k = _skew(w / theta[:, 0].clamp_min(1e-300))
    eye = torch.eye(3, dtype=w.dtype).expand_as(k)
    return eye + torch.sin(theta) * k + (1 - torch.cos(theta)) * (k @ k)


def _straighten(rots: np.ndarray, used: np.ndarray) -> np.ndarray:
    """Turn the world so that y is vertical and z the mean view direction (OpenCV's horizontal wave correction).

    The camera x axes of a panorama taken with a level camera lie in the horizontal plane: the vertical is the
    direction least along them (the smallest eigenvector of their scatter), signed like the camera y axes.
    """
    r = rots[used]
    xs, ys, zs = r[:, 0], r[:, 1], r[:, 2]  # camera axes in world coordinates
    vals, vecs = np.linalg.eigh(xs.T @ xs)
    up = vecs[:, 0]
    if vals[1] < 1e-3 * vals[2]:  # one camera x direction (a vertical row of photos): keep the mean camera y
        up = ys.mean(0) - xs.mean(0) * (ys.mean(0) @ xs.mean(0))
        up /= np.linalg.norm(up)
    up = up if up @ ys.sum(0) > 0 else -up
    forward = zs.sum(0) - up * (up @ zs.sum(0))
    if np.linalg.norm(forward) < 1e-6:  # noqa: PLR2004 - looking straight up or down on average
        return rots
    forward /= np.linalg.norm(forward)
    world = np.stack((np.cross(up, forward), up, forward))
    return rots @ world.T


def _rays(projection: str, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """World directions `[..., 3]` of the projection coordinates `u`, `v` (broadcast)."""
    u, v = torch.broadcast_tensors(u, v)
    if projection == "planar":
        return torch.stack((u, v, torch.ones_like(u)), -1)
    if projection == "cylindrical":
        return torch.stack((torch.sin(u), v, torch.cos(u)), -1)
    return torch.stack((torch.sin(u) * torch.cos(v), torch.sin(v), torch.cos(u) * torch.cos(v)), -1)


def _border(cam: tuple[torch.Tensor, float, torch.Tensor]) -> torch.Tensor:
    """Unit world directions `[M, 3]` of the photo's border pixels, the last one its centre."""
    image, f, rot = cam
    h, w = image.shape[-2:]
    t = torch.linspace(0, 1, _EDGE, device=rot.device)
    one, zero = torch.ones_like(t), torch.zeros_like(t)
    xs = torch.cat((t, one, t, zero, t[:1] * 0 + 0.5)) * (w - 1)
    ys = torch.cat((zero, t, one, t, t[:1] * 0 + 0.5)) * (h - 1)
    c = torch.stack(((xs - (w - 1) / 2) / f, (ys - (h - 1) / 2) / f, torch.ones_like(xs)), -1)
    d = c @ rot  # R^T c for row vectors
    return d / d.norm(dim=-1, keepdim=True)


def _footprint(cam: tuple[torch.Tensor, float, torch.Tensor], projection: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Projection coordinates u, v of the photo's border (longitudes unwrapped around its centre)."""
    image, f, rot = cam
    h, w = image.shape[-2:]
    x, y, z = _border(cam).unbind(-1)
    if projection == "planar":
        if bool((z < _FRONT).any()):
            msg = "the photos reach too far from the panorama centre for projection='planar': use 'cylindrical'"
            raise InputError(msg)
        return x / z, y / z
    lon = torch.atan2(x, z)
    lon = lon[-1] + torch.remainder(lon - lon[-1] + math.pi, 2 * math.pi) - math.pi
    for pole in (-1.0, 1.0):  # a photo with a pole inside spans all longitudes
        p = rot[:, 1] * pole
        if p[2] > 0 and abs(float(p[0] / p[2] * f)) <= (w - 1) / 2 and abs(float(p[1] / p[2] * f)) <= (h - 1) / 2:
            lon = torch.cat((lon, lon.new_tensor([-math.pi, math.pi])))
    if projection == "cylindrical":
        return lon, y / torch.hypot(x, z)
    return lon, torch.asin(y.clamp(-1, 1))


def _canvas(cams: list, projection: str, bands: int) -> _Canvas:
    """The panorama canvas: its projection (`"auto"` resolved), scale, origin and size."""
    if projection == "auto":
        d = torch.cat([_border(cam) for cam in cams])
        wide = float(torch.acos(d[:, 2].clamp(-1, 1)).max())
        high = float(torch.asin(d[:, 1].abs().clamp(max=1)).max())
        projection = "planar" if wide <= _PLANAR else "cylindrical" if high <= _CYLINDER else "spherical"
    scale = float(np.median([f for _, f, _ in cams]))
    boxes = [_footprint(cam, projection) for cam in cams]
    u_lo, u_hi = min(float(u.min()) for u, _ in boxes) * scale, max(float(u.max()) for u, _ in boxes) * scale
    v_lo, v_hi = min(float(v.min()) for _, v in boxes) * scale, max(float(v.max()) for _, v in boxes) * scale
    wrap = projection != "planar" and u_hi - u_lo >= 2 * math.pi * scale
    if wrap:  # a full circle: its width a multiple of the pyramid's step, the scale adjusted to it
        step = 2**bands
        width = max(step, round(2 * math.pi * scale / step) * step)
        v_lo, v_hi = v_lo * width / (2 * math.pi * scale), v_hi * width / (2 * math.pi * scale)
        scale, u_lo = width / (2 * math.pi), -width / 2
        if projection == "spherical":
            v_lo, v_hi = max(v_lo, -math.pi / 2 * scale), min(v_hi, math.pi / 2 * scale)
    else:
        width = math.floor(u_hi) - math.ceil(u_lo) + 1
        u_lo = math.ceil(u_lo)
    height = math.floor(v_hi) - math.ceil(v_lo) + 1
    if height * width > _MAX_PIXELS:
        msg = f"the panorama would have {height}x{width} pixels (over 64 megapixels): lower max_size"
        raise InputError(msg)
    return _Canvas(projection, scale, (float(u_lo), float(math.ceil(v_lo))), (height, width), wrap)


def _region(cam: tuple, canvas: _Canvas, margin: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Canvas rows and columns (index tensors) of the photo's bounding box plus `margin` pixels."""
    u, v = _footprint(cam, canvas.projection)
    dev = u.device
    h, w = canvas.size
    r0 = max(0, math.floor(float(v.min()) * canvas.scale - canvas.origin[1]) - margin)
    r1 = min(h, math.ceil(float(v.max()) * canvas.scale - canvas.origin[1]) + margin + 1)
    c0 = math.floor(float(u.min()) * canvas.scale - canvas.origin[0]) - margin
    c1 = math.ceil(float(u.max()) * canvas.scale - canvas.origin[0]) + margin + 1
    if canvas.wrap:
        cols = torch.arange(c0, c0 + min(c1 - c0, w), device=dev) % w
    else:
        cols = torch.arange(max(0, c0), min(w, c1), device=dev)
    return torch.arange(r0, max(r0, r1), device=dev), cols


def _sample(
    cam: tuple, canvas: _Canvas, rows: torch.Tensor, cols: torch.Tensor, step: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """The photo at canvas `rows` x `cols` (times `step`): values `[3, h, w]` and the feather weight `[h, w]`.

    The weight is `(1 - |2x - 1|)(1 - |2y - 1|)` of the photo coordinates `x, y` (0 and 1 at the centres of its
    first and last pixel), 0 outside; outside the photo the values repeat its edge (for the pyramid).
    """
    image, f, rot = cam
    u = (canvas.origin[0] + cols.float() * step) / canvas.scale
    v = (canvas.origin[1] + rows.float() * step) / canvas.scale
    c = _rays(canvas.projection, u[None, :], v[:, None]) @ rot.T
    h, w = image.shape[-2:]
    front = c[..., 2] > 1e-6  # noqa: PLR2004
    z = torch.where(front, c[..., 2], 1.0)
    px = (f * c[..., 0] / z + (w - 1) / 2).where(front, 0.0).clamp(-w, 2 * w)
    py = (f * c[..., 1] / z + (h - 1) / 2).where(front, 0.0).clamp(-h, 2 * h)
    x, y = px / max(w - 1, 1), py / max(h - 1, 1)
    weight = ((1 - (2 * x - 1).abs()).clamp_min(0) * (1 - (2 * y - 1).abs()).clamp_min(0)) * front
    grid = torch.stack(((px + 0.5) / w * 2 - 1, (py + 0.5) / h * 2 - 1), -1)
    values = tf.grid_sample(image[None], grid[None], mode="bilinear", padding_mode="border", align_corners=False)[0]
    return values, weight


def _gains(cams: list, canvas: _Canvas) -> np.ndarray:
    """Exposure gain of every photo: Brown and Lowe's least squares over the overlaps on a <= 1 MP canvas.

    Minimises `sum_ij N_ij ((g_i I_ij - g_j I_ji)^2 / sigma_N^2 + (1 - g_i)^2 / sigma_g^2)` with `I_ij` the mean
    intensity (RGB norm) of photo `i` where it overlaps photo `j` and `N_ij` the overlap (OpenCV's GainCompensator).
    """
    h, w = canvas.size
    q = min(1.0, math.sqrt(_PREVIEW / (h * w)))
    dev = cams[0][2].device
    rows = torch.arange(max(1, math.floor(h * q)), device=dev)
    cols = torch.arange(max(1, math.floor(w * q)), device=dev)
    valid, value = [], []
    for image, f, rot in cams:
        small = image
        if q < 1:
            size = (max(1, round(image.shape[-2] * q)), max(1, round(image.shape[-1] * q)))
            small = tf.interpolate(image[None], size=size, mode="bilinear", antialias=True, align_corners=False)[0]
            f = f * size[1] / image.shape[-1]  # noqa: PLW2901
        vals, weight = _sample((small, f, rot), canvas, rows, cols, 1 / q)
        valid.append((weight > 0).reshape(-1))
        value.append(vals.norm(dim=0).reshape(-1))
    return solve_gains(torch.stack(valid), torch.stack(value))


def solve_gains(v: torch.Tensor, value: torch.Tensor) -> np.ndarray:
    """Brown and Lowe's gains from `[N, P]` coverage and intensity samples of the photos on one canvas."""
    dtype = torch.float32 if v.device.type == "mps" else torch.float64  # MPS has no float64
    v, value = v.to(dtype), value.to(dtype)
    count = v @ v.T
    mean = ((value * v) @ v.T / count.clamp_min(1)).cpu().numpy()
    count = count.cpu().numpy()
    n = len(v)
    a = np.diag(_GAIN_PRIOR * count.sum(1))
    b = _GAIN_PRIOR * count.sum(1)
    for i in range(n):
        for j in range(n):
            if i != j:
                a[i, i] += 2 * _GAIN_NOISE * mean[i, j] ** 2 * count[i, j]
                a[i, j] -= 2 * _GAIN_NOISE * mean[i, j] * mean[j, i] * count[i, j]
    return np.linalg.solve(a, b)


def _feather(cams: list, gains: np.ndarray, canvas: _Canvas) -> tuple[torch.Tensor, torch.Tensor]:
    dev = cams[0][2].device
    num = torch.zeros(3, *canvas.size, device=dev)
    den = torch.zeros(canvas.size, device=dev)
    for cam, g in zip(cams, gains, strict=True):
        rows, cols = _region(cam, canvas, 1)
        vals, weight = _sample(cam, canvas, rows, cols)
        num[:, rows[:, None], cols] += vals * weight * float(g)
        den[rows[:, None], cols] += weight
    mask = den > 0
    return (num / den.clamp_min(1e-12)).clamp(0, 1) * mask, mask


def _multiband(cams: list, gains: np.ndarray, canvas: _Canvas, bands: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Laplacian pyramid blending: each photo's bands weighted by the blurred mask of where it is the most central."""
    dev = cams[0][2].device
    h, w = canvas.size
    step = 2**bands
    size = (-(-h // step) * step, -(-w // step) * step)
    best = torch.zeros(size, device=dev)
    owner = torch.full(size, -1, dtype=torch.int16 if len(cams) < 2**15 else torch.int32, device=dev)
    regions = []
    for k, cam in enumerate(cams):
        rows, cols = _region(cam, canvas, 8 * step)
        regions.append((rows, cols))
        weight = _sample(cam, canvas, rows, cols)[1]
        sub = best[rows[:, None], cols]
        win = weight > sub
        best[rows[:, None], cols] = torch.where(win, weight, sub)
        owner[rows[:, None], cols] = torch.where(win, k, owner[rows[:, None], cols])
    num = [torch.zeros(1, 3, size[0] >> s, size[1] >> s, device=dev) for s in range(bands + 1)]
    den = [torch.zeros(1, 1, size[0] >> s, size[1] >> s, device=dev) for s in range(bands + 1)]
    for k, (cam, g) in enumerate(zip(cams, gains, strict=True)):
        # the pyramid of one photo on its own window (the region plus the pyramid's reach, aligned to the step):
        # outside it the photo's bands and seam weights are exactly 0, so the canvas-sized work space is not needed
        rows, cols = regions[k]
        wr, wc = _window(rows, cols, size, step, wrap=canvas.wrap)
        image = torch.zeros(1, 3, len(wr), len(wc), device=dev)
        image[0, :, (rows - wr[0])[:, None], (cols - wc[0]) % size[1]] = _sample(cam, canvas, rows, cols)[0] * float(g)
        lap = _laplacian(image, bands, canvas.wrap)
        del image
        seam = _gaussian((owner[wr[:, None], wc] == k).float()[None, None], bands, canvas.wrap)
        for s in range(bands + 1):
            ri, ci = wr[:: 1 << s] >> s, wc[:: 1 << s] >> s
            num[s][0][:, ri[:, None], ci] += lap[s][0] * seam[s][0]
            den[s][0][:, ri[:, None], ci] += seam[s][0]
        del lap, seam
        if dev.type == "cuda":  # the windows differ in size: give their blocks back, or they fragment the memory
            torch.cuda.empty_cache()
    del owner
    for s in range(bands + 1):  # num / den in place, one level at a time
        num[s] /= den[s].clamp_min_(1e-8)
        den[s] = None  # ty: ignore[invalid-assignment]
    out = num[bands]
    for s in range(bands - 1, -1, -1):
        out = _up(out, canvas.wrap).add_(num[s])
        num[s] = None  # ty: ignore[invalid-assignment]
    mask = best[:h, :w] > 0
    return out[0, :, :h, :w].clamp(0, 1) * mask, mask


def _window(
    rows: torch.Tensor, cols: torch.Tensor, size: tuple[int, int], step: int, *, wrap: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Canvas rows and columns of the `step`-aligned window around a region plus the pyramid reach (columns wrap)."""
    pad = 4 * step
    r0, c0 = int(rows[0]) - pad, int(cols[0]) - pad
    r1, c1 = int(rows[-1]) + 1 + pad, int(cols[0]) + len(cols) + pad
    r0, r1 = max(0, r0 // step * step), min(size[0], -(-r1 // step) * step)
    c0, c1 = c0 // step * step, -(-c1 // step) * step
    if not wrap:
        c0, c1 = max(0, c0), min(size[1], c1)
    if c1 - c0 >= size[1]:
        c0, c1 = 0, size[1]
    dev = rows.device
    return torch.arange(r0, r1, device=dev), torch.arange(c0, c1, device=dev) % size[1]


def _blur(x: torch.Tensor, wrap: bool) -> torch.Tensor:  # noqa: FBT001
    """5-tap binomial blur of `[B, C, H, W]` (edges repeated; columns circular for a full circle)."""
    c = x.shape[1]
    k = torch.tensor(_KERNEL, dtype=x.dtype, device=x.device)
    x = tf.pad(x, (2, 2, 0, 0), mode="circular" if wrap else "replicate")
    x = tf.conv2d(x, k.view(1, 1, 1, 5).expand(c, 1, 1, 5), groups=c)
    return tf.conv2d(tf.pad(x, (0, 0, 2, 2), mode="replicate"), k.view(1, 1, 5, 1).expand(c, 1, 5, 1), groups=c)


def _up(x: torch.Tensor, wrap: bool) -> torch.Tensor:  # noqa: FBT001
    """Bilinear 2x upsampling (columns circular for a full circle)."""
    x = tf.pad(x, (1, 1, 0, 0), mode="circular" if wrap else "replicate")
    return tf.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)[..., 2:-2]


def _gaussian(x: torch.Tensor, bands: int, wrap: bool) -> list[torch.Tensor]:  # noqa: FBT001
    out = [x]
    for _ in range(bands):
        out.append(_blur(out[-1], wrap)[..., ::2, ::2])
    return out


def _laplacian(x: torch.Tensor, bands: int, wrap: bool) -> list[torch.Tensor]:  # noqa: FBT001
    g = _gaussian(x, bands, wrap)
    return [g[s] - _up(g[s + 1], wrap) for s in range(bands)] + [g[bands]]
