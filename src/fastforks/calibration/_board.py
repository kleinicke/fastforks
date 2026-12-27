"""Checkerboard corner detection: saddle points on the GPU, a grid grown from corner directions, sub-pixel refinement.

1. Saddle response `Ixy^2 - Ixx Iyy` (Gaussian derivatives) at a detection size (long side <= 1024 px), local
   maxima.
2. Each maximum is kept when a circle around it crosses exactly four dark/bright edges in two opposite pairs; the
   pairs give the corner's two grid directions.
3. A grid grows from a seed: each corner links to the nearest corner along each of its directions; links that do
   not agree are dropped. The grid must have the board's size (holes inside up to 10 % are predicted from their
   neighbours and refined like the others).
4. Sub-pixel position at full size (Foerstner / `cv2.cornerSubPix`: the point where the image gradients in a
   window are orthogonal to the offsets), window from the local corner spacing.
5. Order: row-major with `board = (columns, rows)` inner corners as OpenCV; column axis to the right of the row
   axis in the image (the board seen from the front); corner 0 next to a dark outer square when
   `columns + rows` is odd (unique), else the corner nearest the image's top left.

The detection size falls back to half when the first size finds no board (strong blur, large squares).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as F
else:
    torch = lazy("torch")
    F = lazy("torch.nn.functional")

_DETECT_SIDE = 1024
_SAMPLES = 32
_RADII = (3.5, 5.5)  # ring radii of the X-junction test: small boards, and corners the peak misses by ~1 px
_SIGMA = 1.5
_COS_LINK = math.cos(math.radians(22))
_HOLES = 0.1
_KNN = 16  # link candidates per corner: its nearest candidates
_RATIO = 1.8
_SEEDS = 24
_CHUNK = 8  # images per filter batch on the GPU
_STRAIGHT = 0.5  # a grid step may differ from the previous one along its row by half a square


def _gauss(sigma: float) -> tuple[list[float], list[float], list[float]]:
    """Gaussian taps and its first and second derivative (radius `3 sigma`)."""
    r = max(1, math.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    return g.tolist(), (-x / sigma**2 * g).tolist(), ((x * x / sigma**4 - 1 / sigma**2) * g).tolist()


def _taps(img: torch.Tensor, k: list[float], dim: int) -> torch.Tensor:
    """Correlation of `img` with the taps `k` along `dim` (-1 or -2), reflect padding.

    Shifted multiply-adds on the CPU (5x faster than `conv2d` with a 1-D kernel there), `conv2d` on a GPU.
    """
    r, n = len(k) // 2, img.shape[dim]
    p = F.pad(img, (r, r, 0, 0) if dim == -1 else (0, 0, r, r), mode="reflect")
    if img.is_cuda:
        w = _weights(tuple(k), img.device, img.dtype)
        return F.conv2d(p, w.view(1, 1, 1, -1) if dim == -1 else w.view(1, 1, -1, 1))
    out = p.narrow(dim, 0, n) * k[0]
    for i in range(1, len(k)):
        out.add_(p.narrow(dim, i, n), alpha=k[i])
    return out


@functools.lru_cache(maxsize=64)
def _weights(k: tuple[float, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(k, device=device, dtype=dtype)  # one host-to-device copy per filter and device, not per call


def _sep(img: torch.Tensor, kx: list[float], ky: list[float]) -> torch.Tensor:
    """Separable correlation of `[B, 1, H, W]` with `kx` along x and `ky` along y (reflect padding)."""
    return _taps(_taps(img, kx, -1), ky, -2)


def _local_max(x: torch.Tensor, r: int) -> torch.Tensor:
    """The maximum over the `(2 r + 1)^2` window around each pixel (separable, shifted maxima)."""
    for dim in (-1, -2):
        n = x.shape[dim]
        p = F.pad(x, (r, r, 0, 0) if dim == -1 else (0, 0, r, r), value=-math.inf)
        out = p.narrow(dim, 0, n).clone()
        for i in range(1, 2 * r + 1):
            torch.maximum(out, p.narrow(dim, i, n), out=out)
        x = out
    return x


def smooth(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur of `[B, 1, H, W]`."""
    g, _, _ = _gauss(sigma)
    return _sep(img, g, g)


def saddle_response(img: torch.Tensor, sigma: float = _SIGMA) -> torch.Tensor:
    """`Ixy^2 - Ixx Iyy` (positive at saddles) of `[B, 1, H, W]` at scale `sigma`, scale-normalised."""
    g, d1, d2 = _gauss(sigma)
    ixx, iyy, ixy = _sep(img, d2, g), _sep(img, g, d2), _sep(img, d1, d1)
    return (ixy * ixy - ixx * iyy) * sigma**4


def _sample(img: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """Bilinear samples of `img [B, 1, H, W]` at pixel positions `xy [B, ..., 2]` (border clamp)."""
    h, w = img.shape[-2:]
    grid = torch.stack((2 * xy[..., 0] / max(w - 1, 1) - 1, 2 * xy[..., 1] / max(h - 1, 1) - 1), -1)
    flat = grid.reshape(img.shape[0], -1, 1, 2).to(img.dtype)
    out = F.grid_sample(img, flat, mode="bilinear", padding_mode="border", align_corners=True)
    return out.reshape(xy.shape[:-1])


@dataclass
class Cands:
    """Corner candidates of one image at detection size.

    `dirs[:, 0]` and `dirs[:, 1]` are the two edge directions through each corner (unit vectors, sign arbitrary),
    `contrast` the bright - dark range around it, `nbr [n, k]` the nearest other candidates (nearest first) and
    `side [n, k, 2]` the bright - dark difference across the segment to each of them (see `_edge_sides`).
    """

    xy: np.ndarray
    dirs: np.ndarray
    score: np.ndarray
    contrast: np.ndarray
    nbr: np.ndarray
    side: np.ndarray


def candidates(img: torch.Tensor, keep: int, side: float = 0.2) -> list[Cands]:
    """Corner candidates of a batch `[B, 1, h, w]` at detection size, per image.

    `side`: how far from a link the edge test looks, as a fraction of the link's length (see `_edge_sides`).
    """
    resp = saddle_response(img)
    peak = _local_max(resp, 3)
    resp = torch.where((resp == peak) & (resp > 0), resp, torch.zeros_like(resp))
    resp[..., :4, :] = resp[..., -4:, :] = 0
    resp[..., :, :4] = resp[..., :, -4:] = 0
    flat = resp.flatten(1)
    nz = flat[0].nonzero()[:, 0] if flat.shape[0] == 1 else None
    if nz is not None and len(nz):  # one image (the CPU): top-k of the few maxima, 7x faster than of all pixels
        score, j = flat[0, nz].topk(min(keep, len(nz)))
        score, idx = score[None], nz[j][None]
    else:
        score, idx = flat.topk(min(keep, flat.shape[1]), dim=1)
    w = img.shape[-1]
    xy = torch.stack(((idx % w).float(), (idx // w).float()), -1)  # [B, k, 2]
    blurred = smooth(img, 1.0)
    ang = torch.arange(_SAMPLES, device=img.device) * (2 * math.pi / _SAMPLES)
    ring = torch.stack((torch.cos(ang), torch.sin(ang)), -1)  # [S, 2]
    ok, dirs, contrast = _edges(_sample(blurred, xy[:, :, None] + _RADII[0] * ring), ang)
    for radius in _RADII[1:]:  # the larger ring wins where both pass: longer chords, better directions
        ok2, dirs2, contrast2 = _edges(_sample(blurred, xy[:, :, None] + radius * ring), ang)
        dirs = torch.where(ok2[..., None, None], dirs2, dirs)
        contrast = torch.where(ok2, contrast2, contrast)
        ok = ok | ok2
    good = ok & (score > 0.1 * score.amax(1, keepdim=True).clamp_min(1e-12))
    nbr, sides = _edge_sides(blurred, xy, good, side)
    xy, dirs, weight = xy.cpu().double().numpy(), dirs.cpu().double().numpy(), (contrast * score).cpu().numpy()
    contrast, good, nbr, sides = (
        contrast.cpu().double().numpy(),
        good.cpu().numpy(),
        nbr.cpu().numpy(),
        sides.cpu().numpy(),
    )
    out = []
    for b, g in enumerate(good):
        n = int(g.sum())
        local = np.cumsum(g) - 1  # candidate index -> index among the good ones
        k = min(nbr.shape[-1], max(n - 1, 0))  # the good neighbours come first (bad ones are infinitely far)
        out.append(Cands(xy[b][g], dirs[b][g], weight[b][g], contrast[b][g], local[nbr[b][g, :k]], sides[b][g, :k]))
    return out


def _edge_sides(
    blurred: torch.Tensor, xy: torch.Tensor, good: torch.Tensor, side: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The `_KNN` nearest good candidates of each candidate and the side differences across each segment.

    At a quarter and three quarters of the segment: the image on its left minus on its right, `side` times the
    segment length (at least 1 px) away (ChArUco: inside the white margin around the markers). Computed on the
    device, so the image never goes to the host.
    """
    b, n = good.shape
    dist = torch.cdist(xy, xy)
    dist.masked_fill_(~(good[:, None] & good[:, :, None]), math.inf)
    dist.diagonal(dim1=1, dim2=2).fill_(math.inf)
    k = min(_KNN, max(n - 1, 1))
    nbr = dist.topk(k, -1, largest=False).indices  # [b, n, k], nearest first
    seg = torch.gather(xy, 1, nbr.reshape(b, -1, 1).expand(-1, -1, 2)).reshape(b, n, k, 2) - xy[:, :, None]
    length = seg.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    normal = torch.stack((-seg[..., 1], seg[..., 0]), -1) / length * (side * length).clamp_min(1.0)
    frac = torch.tensor([0.25, 0.75], device=xy.device, dtype=xy.dtype)[:, None]
    mid = xy[:, :, None, None] + frac * seg[:, :, :, None]  # [b, n, k, 2, 2]
    vals = _sample(blurred, torch.stack((mid + normal[:, :, :, None], mid - normal[:, :, :, None]), -2))
    return nbr, vals[..., 0] - vals[..., 1]  # [b, n, k, 2]


def _edges(vals: torch.Tensor, ang: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """X-junction test on ring samples `[..., S]`: four sign changes in two opposite pairs; directions, contrast."""
    s = vals.shape[-1]
    c = vals - vals.mean(-1, keepdim=True)
    nxt = c.roll(-1, -1)
    change = (c > 0) != (nxt > 0)
    count = change.sum(-1)
    contrast = vals.amax(-1) - vals.amin(-1)
    ok = (count == 4) & (contrast > 0.05)  # noqa: PLR2004 - an X-junction has four edges
    # sub-sample crossing angles: linear interpolation between sample i and i + 1
    frac = (c / (c - nxt).where(change, torch.ones_like(c))).clamp(0, 1)
    cross = (ang + frac * (2 * math.pi / s)).where(change, torch.full_like(c, math.inf))
    first4 = cross.sort(-1).values[..., :4]
    first4 = torch.where(first4.isfinite(), first4, torch.zeros_like(first4))
    d02 = (first4[..., 2] - first4[..., 0]) - math.pi
    d13 = (first4[..., 3] - first4[..., 1]) - math.pi
    ok &= (d02.abs() < math.radians(25)) & (d13.abs() < math.radians(25))
    a = first4[..., 0] + 0.5 * d02
    b = first4[..., 1] + 0.5 * d13
    ok &= ((b - a) > math.radians(20)) & ((b - a) < math.radians(160))
    dirs = torch.stack((torch.stack((a.cos(), a.sin()), -1), torch.stack((b.cos(), b.sin()), -1)), -2)
    return ok, dirs, contrast


def _links(c: Cands) -> np.ndarray:
    """`[n, 4]` nearest corner along `+d0, -d0, +d1, -d1` of each corner (or -1).

    A link goes to one of the `_KNN` nearest candidates, must be direction-compatible and follow one board edge.
    """
    xy, dirs, nbr = c.xy, c.dirs, c.nbr
    n = len(xy)
    full = np.linalg.norm(xy[None] - xy[:, None], axis=-1)  # [i, j]
    np.fill_diagonal(full, np.inf)
    dist = np.take_along_axis(full, nbr, 1)
    unit = (xy[nbr] - xy[:, None]) / np.maximum(dist, 1e-9)[..., None]  # [n, k, 2]: from i to j
    # j has one of its directions along the link, and so has i
    compat = np.abs((unit[:, :, None] * dirs[nbr]).sum(-1)).max(-1) > _COS_LINK
    along = np.abs((unit[:, :, None] * dirs[:, None]).sum(-1)).max(-1) > _COS_LINK
    test = compat & along
    ii, kk = np.nonzero(test)
    test[ii, kk] = _edge(c, ii, kk)
    out = np.full((n, 4), -1)
    rows_ = np.arange(n)
    for slot, (d, sign) in enumerate(_SLOT_DIR):
        cos = sign * (unit * dirs[:, None, d]).sum(-1)
        cand = np.where((cos > _COS_LINK) & test, dist, np.inf)
        best = cand.argmin(1)
        has = np.isfinite(cand[rows_, best])
        out[has, slot] = nbr[rows_, best][has]
    # mutual links only: clutter next to the board links to a corner, the corner links back elsewhere
    linked = np.zeros((n, n), dtype=bool)
    r, slots = np.nonzero(out >= 0)
    linked[r, out[r, slots]] = True
    keep = (out >= 0) & linked[np.clip(out, 0, None), rows_[:, None]]
    out = np.where(keep, out, -1)
    # along one direction both neighbours are about equally far (perspective changes the spacing slowly)
    for d in (0, 2):
        a, b = out[:, d], out[:, d + 1]
        both = (a >= 0) & (b >= 0)
        la = np.where(both, full[rows_, np.clip(a, 0, None)], 1.0)
        lb = np.where(both, full[rows_, np.clip(b, 0, None)], 1.0)
        out[both & (la > _RATIO * lb), d] = -1
        out[both & (lb > _RATIO * la), d + 1] = -1
    return out


def _edge(c: Cands, i: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Whether each segment from `i` to its `k`-th neighbour is one board edge.

    At a quarter and three quarters of its length the image is dark on one side and bright on the other, the same
    side both times. A diagonal of a sheared square (same colour both sides) and a link over a missed corner (the
    sides swap) fail.
    """
    s0, s1 = c.side[i, k, 0], c.side[i, k, 1]
    need = 0.4 * np.minimum(c.contrast[i], c.contrast[c.nbr[i, k]])
    return (s0 * s1 > 0) & (np.abs(s0) > need) & (np.abs(s1) > need)


_STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))  # +u, -u, +v, -v
_SLOT_DIR = ((0, 1), (0, -1), (1, 1), (1, -1))  # slot -> (direction index, sign)


def _grow(seed: int, xy: np.ndarray, dirs: np.ndarray, nb: np.ndarray) -> dict[int, tuple[int, int]] | None:
    """Grid coordinates of the corners reachable from `seed`; None on conflicting links."""
    coords = {seed: (0, 0)}
    taken = {(0, 0): seed}
    maps = {seed: (0, 1, 2, 3)}  # step index -> slot
    queue = [seed]
    conflicts = 0
    pts = xy.tolist()
    while queue:
        i = queue.pop()
        ci = coords[i]
        for s, step in enumerate(_STEPS):
            j = int(nb[i, maps[i][s]])
            if j < 0:
                continue
            cj = (ci[0] + step[0], ci[1] + step[1])
            if coords.get(j) == cj:  # the link back, or a loop that closes consistently
                continue
            if not _fits(pts[j], cj, taken, pts):  # a link that skips a missed corner or turns: j is reached elsewhere
                continue
            if j in coords or cj in taken:  # a loop closing elsewhere: a broken link, not followed
                conflicts += 1
                continue
            back = _back_slot(i, j, xy, dirs, nb)
            maps[j] = _slots(i, j, s, back, maps[i], dirs)
            coords[j], taken[cj] = cj, j
            queue.append(j)
        if conflicts > max(4, len(coords) // 8):  # a few broken links at the board edge are fine, a mesh is not
            return None
    return coords


def _fits(p: list[float], c: tuple[int, int], taken: dict[tuple[int, int], int], pts: list[list[float]]) -> bool:
    """Whether `p` agrees with where the corners labelled so far put grid cell `c`.

    Checks the straight continuation of a row or column and the parallelogram of two neighbours, each within
    `_STRAIGHT` of its own square size.
    """
    u, v = c
    px, py = p
    hypot, get = math.hypot, taken.get
    for du, dv in _STEPS:
        ia = get((u - du, v - dv))
        if ia is None:  # every test below needs the neighbour a
            continue
        a = pts[ia]
        ib = get((u - 2 * du, v - 2 * dv))
        if ib is not None:
            b = pts[ib]
            if hypot(px - 2 * a[0] + b[0], py - 2 * a[1] + b[1]) > _STRAIGHT * hypot(a[0] - b[0], a[1] - b[1]):
                return False
        for eu, ev in ((dv, du), (-dv, -du)):  # the two perpendicular steps
            ie, jf = get((u - eu, v - ev)), get((u - du - eu, v - dv - ev))
            if ie is not None and jf is not None:
                e, f = pts[ie], pts[jf]
                side = min(hypot(a[0] - f[0], a[1] - f[1]), hypot(e[0] - f[0], e[1] - f[1]))
                if hypot(px - a[0] - e[0] + f[0], py - a[1] - e[1] + f[1]) > _STRAIGHT * side:
                    return False
    return True


def _vec(dirs: np.ndarray, node: int, slot: int) -> np.ndarray:
    k, sign = _SLOT_DIR[slot]
    return sign * dirs[node, k]


def _back_slot(i: int, j: int, xy: np.ndarray, dirs: np.ndarray, nb: np.ndarray) -> int:
    back = [k for k in range(4) if nb[j, k] == i]
    if back:
        return back[0]
    d = xy[i] - xy[j]
    return int(np.argmax([_vec(dirs, j, k) @ d for k in range(4)]))


def _slots(i: int, j: int, s: int, back: int, mi: tuple[int, ...], dirs: np.ndarray) -> tuple[int, ...]:  # noqa: PLR0913, PLR0917 - one link of the walk
    """Step -> slot map of `j`, reached from `i` by step `s` and linking back through slot `back`."""
    m = [0, 0, 0, 0]
    m[s ^ 1] = back
    m[s] = back ^ 1
    perp = (2, 3) if s < 2 else (0, 1)  # noqa: PLR2004 - steps 0, 1 are along u
    free = (2, 3) if back < 2 else (0, 1)  # noqa: PLR2004 - slots 0, 1 are direction 0
    ref = _vec(dirs, i, mi[perp[0]])
    first = free[0] if _vec(dirs, j, free[0]) @ ref > 0 else free[1]
    m[perp[0]], m[perp[1]] = first, first ^ 1
    return tuple(m)


def assemble(c: Cands, board: tuple[int, int]) -> np.ndarray | None:
    """The board's corners `[rows, cols, 2]` (unordered orientation) from candidates, or None."""
    cols, rows = board
    xy, dirs, score = c.xy, c.dirs, c.score
    if len(xy) < 0.5 * cols * rows:
        return None
    nb = _links(c)
    order = np.argsort(-score * ((nb >= 0).sum(1) == 4))  # noqa: PLR2004
    tried: set[int] = set()
    for seed in order[:_SEEDS]:
        if int(seed) in tried:
            continue
        coords = _grow(int(seed), xy, dirs, nb)
        if coords is None:
            tried.add(int(seed))
            continue
        tried.update(coords)
        grid = _to_grid(coords, xy, board)
        if grid is not None:
            return grid
    return None


def _to_grid(coords: dict[int, tuple[int, int]], xy: np.ndarray, board: tuple[int, int]) -> np.ndarray | None:
    cols, rows = board
    c = np.array(list(coords.values()))
    c -= c.min(0)
    gw, gh = c.max(0) + 1
    occ = np.zeros((gh, gw), dtype=bool)
    occ[c[:, 1], c[:, 0]] = True
    best = None  # the board-sized window holding the most corners (clutter can extend the grid at an edge)
    for w, h in {(cols, rows), (rows, cols)}:
        for y0 in range(gh - h + 1):
            for x0 in range(gw - w + 1):
                count = int(occ[y0 : y0 + h, x0 : x0 + w].sum())
                if best is None or count > best[0]:
                    best = (count, x0, y0, w, h)
    if best is None:
        return None
    count, x0, y0, w, h = best
    if len(c) - count > min(w, h) // 2:  # stray clutter outside, not a row of corners: a larger board
        return None
    sel = (c[:, 0] >= x0) & (c[:, 0] < x0 + w) & (c[:, 1] >= y0) & (c[:, 1] < y0 + h)
    grid = np.full((h, w, 2), np.nan)
    grid[c[sel, 1] - y0, c[sel, 0] - x0] = xy[np.array(list(coords))[sel]]
    missing = np.isnan(grid[..., 0])
    if missing.sum() > _HOLES * cols * rows:
        return None
    return _fill(grid) if missing.any() else grid


def _fill(grid: np.ndarray) -> np.ndarray | None:
    """Predict missing corners from neighbours (midpoints, then extrapolation); None if some stay unknown."""
    g = grid.copy()
    for _ in range(4):
        miss = np.argwhere(np.isnan(g[..., 0]))
        if len(miss) == 0:
            return g
        for v, u in miss:
            preds = []
            for dv, du in ((0, 1), (1, 0)):
                a = (v - dv, u - du)
                b = (v + dv, u + du)
                if _inside(g, a) and _inside(g, b) and not np.isnan(g[a][0]) and not np.isnan(g[b][0]):
                    preds.append(0.5 * (g[a] + g[b]))
                for sgn in (1, -1):
                    p1 = (v - sgn * dv, u - sgn * du)
                    p2 = (v - 2 * sgn * dv, u - 2 * sgn * du)
                    if _inside(g, p1) and _inside(g, p2) and not np.isnan(g[p1][0]) and not np.isnan(g[p2][0]):
                        preds.append(2 * g[p1] - g[p2])
            if preds:
                g[v, u] = np.mean(preds[:2], 0)
    return None if np.isnan(g).any() else g


def _inside(g: np.ndarray, p: tuple[int, int]) -> bool:
    return 0 <= p[0] < g.shape[0] and 0 <= p[1] < g.shape[1]


def orient(grid: np.ndarray, board: tuple[int, int], img: torch.Tensor) -> np.ndarray:
    """Row-major corners `[cols * rows, 2]` in the canonical order (see the module docstring)."""
    cols, rows = board
    g = grid
    if g.shape[:2] != (rows, cols):
        g = g.transpose(1, 0, 2)
    if cols == rows:  # the u axis closest to the image x axis
        du, dv = np.diff(g, axis=1).mean((0, 1)), np.diff(g, axis=0).mean((0, 1))
        if abs(du[0]) < abs(dv[0]):
            g = g.transpose(1, 0, 2)
    du, dv = np.diff(g, axis=1).mean((0, 1)), np.diff(g, axis=0).mean((0, 1))
    if du[0] * dv[1] - du[1] * dv[0] < 0:
        g = g[::-1]
    if (cols + rows) % 2:
        if _outer_bright(g, img):
            g = g[::-1, ::-1]
    elif g[0, 0].sum() > g[-1, -1].sum():
        g = g[::-1, ::-1]
    return np.ascontiguousarray(g).reshape(-1, 2)


def _outer_bright(g: np.ndarray, img: torch.Tensor) -> bool:
    """Whether the square diagonally outside corner (0, 0) is the brighter colour (parity vote over all corners)."""
    du = np.gradient(g, axis=1)
    dv = np.gradient(g, axis=0)
    out = g - 0.5 * (du + dv)  # centre of the square diagonally outside each corner
    inn = g + 0.5 * (du - dv)  # centre of its neighbour along u: the other colour
    pts = torch.from_numpy(np.stack((out, inn))).to(img.device, torch.float32)
    vals = _sample(img, pts[None])[0].cpu().numpy()
    diff = vals[0] - vals[1]
    parity = (-1.0) ** np.add.outer(np.arange(g.shape[0]), np.arange(g.shape[1]))
    return float((diff * parity).sum()) > 0


def refine_corners(img: torch.Tensor, xy: np.ndarray, half: int | np.ndarray, iterations: int = 20) -> np.ndarray:
    """Sub-pixel corners `[B, n, 2]` of `img [B, 1, H, W]` (full size) from `xy [B, n, 2]`.

    Foerstner's gradient-orthogonality fixed point (as `cv2.cornerSubPix`) on the pixel grid: central-difference
    gradients at whole pixels, never interpolated (interpolated samples pull corners towards pixel centres by up to
    0.03 px), weighted by a Gaussian around the estimate that fades out over one pixel at the window edge, so the
    weights move smoothly with it. The window is `(2 half + 1)^2`; `half` is one size, one per image `[B]` or one per
    corner `[B, n]`.
    """
    if img.device.type == "mps":  # no float64 there
        img = img.cpu()
    dev = img.device
    b_, h, w = img.shape[0], img.shape[-2], img.shape[-1]
    halves = np.asarray(half)
    halves = np.broadcast_to(halves, xy.shape[:2]) if halves.ndim == 2 else np.broadcast_to(halves, (xy.shape[0],))  # noqa: PLR2004
    top = int(halves.max()) + 1
    o = torch.arange(-top, top + 1, device=dev)
    oy, ox = torch.meshgrid(o, o, indexing="ij")
    off = torch.stack((ox, oy), -1).reshape(-1, 2)  # [W, 2] whole-pixel offsets
    hb = torch.from_numpy(halves.astype(np.float64).reshape(b_, -1)).to(dev)[..., None]  # [B, 1 | n, 1]
    sigma2 = 2 * (0.5 * hb + 0.5) ** 2
    pad = F.pad(img.double(), (1, 1, 1, 1), mode="replicate")[:, 0]
    gx = (pad[:, 1:-1, 2:] - pad[:, 1:-1, :-2]).reshape(b_, -1)  # [B, H * W]
    gy = (pad[:, 2:, 1:-1] - pad[:, :-2, 1:-1]).reshape(b_, -1)
    p0 = torch.from_numpy(xy).to(dev, torch.float64)
    p = p0
    for _ in range(iterations):
        q = torch.round(p)[..., None, :].long() + off  # [B, n, W, 2]
        valid = (q[..., 0] >= 0) & (q[..., 0] < w) & (q[..., 1] >= 0) & (q[..., 1] < h)
        idx = (q[..., 1].clamp(0, h - 1) * w + q[..., 0].clamp(0, w - 1)).reshape(b_, -1)
        ax = gx.gather(1, idx).reshape(q.shape[:-1])
        ay = gy.gather(1, idx).reshape(q.shape[:-1])
        d = q - p[..., None, :]  # [B, n, W, 2]
        taper = (hb[..., None] + 0.5 - d.abs()).clamp(0, 1).prod(-1)  # 1 inside the window, 0 a pixel outside
        wgt = torch.exp(-(d * d).sum(-1) / sigma2) * taper * valid
        a, b, c = (wgt * ax * ax).sum(-1), (wgt * ax * ay).sum(-1), (wgt * ay * ay).sum(-1)
        bx = (wgt * (ax * ax * d[..., 0] + ax * ay * d[..., 1])).sum(-1)  # relative to p: float64 keeps precision
        by = (wgt * (ax * ay * d[..., 0] + ay * ay * d[..., 1])).sum(-1)
        det = a * c - b * b
        good = det > 1e-12 * (a + c).square().clamp_min(1e-20)
        new = p + torch.stack(((c * bx - b * by) / det, (a * by - b * bx) / det), -1)
        # a corner that leaves its start window (blank or edge-only patch) keeps its start, as cv2.cornerSubPix
        new = torch.where(good[..., None] & ((new - p0).abs() <= hb).all(-1, keepdim=True), new, p0)
        shift = (new - p).norm(dim=-1).max()
        p = new
        if float(shift) < 1e-4:  # noqa: PLR2004 - converged to a ten-thousandth of a pixel
            break
    return p.cpu().numpy()


def find(gray: torch.Tensor, board: tuple[int, int]) -> list[np.ndarray | None]:
    """Corners `[cols * rows, 2]` (pixels, float64) of each image of `gray [B, 1, H, W]` in `[0, 1]`, or None."""
    h, w = gray.shape[-2:]
    out: list[np.ndarray | None] = [None] * gray.shape[0]
    keep = 4 * board[0] * board[1] + 256
    scale = min(1.0, _DETECT_SIDE / max(h, w))
    todo = list(range(gray.shape[0]))
    jobs: dict[int, list[tuple[int, int, np.ndarray]]] = {}  # window half size (CPU) -> (image, half, corners)
    for _ in range(3):
        if not todo or min(h, w) * scale < 64:  # noqa: PLR2004 - too small to search further
            break
        # one image at a time on the CPU (the filters stay in the cache), a few on the GPU (bounded memory)
        step = _CHUNK if gray.is_cuda else 1
        found: list[Cands] = []
        for k in range(0, len(todo), step):
            part = gray[todo[k : k + step]]
            small = part if scale == 1 else F.interpolate(part, scale_factor=scale, mode="bilinear", antialias=True)
            found += candidates(small, keep)
        failed = []
        for b, cands in zip(todo, found, strict=True):
            grid = assemble(cands, board)
            if grid is None:
                failed.append(b)
                continue
            grid = (grid + 0.5) / scale - 0.5
            corners = orient(grid, board, gray[b : b + 1])
            spacing = _spacing(corners.reshape(board[1], board[0], 2))
            half = int(np.clip(round(0.3 * spacing), 2, 25))
            jobs.setdefault(0 if gray.is_cuda else half, []).append((b, half, corners))
        todo, scale = failed, scale / 2
    # one refinement per window size on the CPU (no wasted window pixels), mixed sizes in one batch on a GPU
    for items in jobs.values():
        for k in range(0, len(items), _CHUNK):
            part = items[k : k + _CHUNK]
            ids = [b for b, _, _ in part]
            fine = refine_corners(gray[ids], np.stack([c for _, _, c in part]), np.array([h for _, h, _ in part]))
            for b, f in zip(ids, fine, strict=True):
                out[b] = f
    return out


def _spacing(grid: np.ndarray) -> float:
    """A low quantile of the neighbour distances of a corner grid (the narrowest squares)."""
    d = np.concatenate(
        (np.linalg.norm(np.diff(grid, axis=0), axis=-1).ravel(), np.linalg.norm(np.diff(grid, axis=1), axis=-1).ravel())
    )
    return float(np.quantile(d, 0.1))
