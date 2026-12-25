# ruff: noqa: PLR2004 - small geometric constants of the OpenCV / Clipper code reproduced here
"""DB text-detection boxes as PaddleOCR / PaddleX `DBPostProcess` (quad boxes, `score_mode="fast"`), in NumPy.

Upstream runs OpenCV and pyclipper per contour of the binary map; this reproduces their arithmetic (float32 where
OpenCV computes in float32) so the boxes come out the same:

- contours: one per 8-connected component of the map (`components`); the convex hull of a component's pixels equals
  that of its outer contour, ordered as `cv2.convexHull` orders a contour's hull. Upstream's `RETR_LIST` also returns
  hole contours; they are dropped here (a hole's box is scored on the hole and rarely passes `box_thresh`)
- `cv2.minAreaRect` (rotating calipers in float32) -> `cv2.boxPoints` -> upstream `get_mini_boxes`
- `box_score_fast`: mean of the map inside `cv2.fillPoly` of the truncated box
- `unclip`: pyclipper's round-join offset of the truncated box (Clipper 6.4.2 `ClipperOffset`); the final union of a
  convex polygon with itself only drops collinear points and changes the start, which `cv2.convexHull` undoes
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

__all__ = ["Rows", "boxes_from_rows", "hull_order", "integer_hull", "min_area_rect", "mini_boxes", "offset_round"]

F32 = np.float32
_RUNS = 16  # `_line`: slice writes up to this many minor-axis steps, an index array above
Rows = tuple[np.ndarray, np.ndarray, np.ndarray]  # one component: rows y (ascending), leftmost x, rightmost x
ARC_TOLERANCE = 0.25  # fixed: pyclipper's default (Clipper def_arc_tolerance)
# `min_area_rect`: bit b of a code is `right[j, i]` of the b-th pair (j, i) below (flat j * 4 + i); `_MAIN[code]` is
# OpenCV's choice `main = 1 if right[1, 0]`, then `2 if right[2, main]`, then `3 if right[3, main]`
_PAIRS = ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2))
_PAIR_BITS = np.zeros(16, np.int64)
_PAIR_BITS[[j * 4 + i for j, i in _PAIRS]] = 1 << np.arange(len(_PAIRS))


def _main_caliper(code: int) -> int:
    bit = {pair: code >> b & 1 for b, pair in enumerate(_PAIRS)}
    main = bit[1, 0]
    main = 2 if bit[2, main] else main
    return 3 if bit[3, main] else main


_MAIN = np.array([_main_caliper(c) for c in range(1 << len(_PAIRS))], np.int64)


def _chain(pts: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Andrew's monotone chain over sorted points: the left turns only (cross product inline, the hot loop)."""
    out: list[tuple[int, int]] = []
    for p in pts:
        px, py = p
        while len(out) > 1:
            (ox, oy), (ax, ay) = out[-2], out[-1]
            if (ax - ox) * (py - oy) - (ay - oy) * (px - ox) > 0:
                break
            out.pop()
        out.append(p)
    return out


def integer_hull(points: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Strict convex hull (no collinear points) of integer points, positive area (`cv2.convexHull` orientation)."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts
    return _chain(pts)[:-1] + _chain(reversed(pts))[:-1]


def _area2(poly: Sequence[tuple[int, int]]) -> int:
    return sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, [*poly[1:], poly[0]], strict=True))


def hull_order(path: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """`cv2.convexHull(path)` of a simple polygon.

    Hull vertices in path order, rotated to start at the first one (path with positive area), or reversed from the
    last one (negative area).
    """
    hull = integer_hull(path)
    if len(hull) < 3:
        return hull
    first = {}
    for i, p in enumerate(path):
        first.setdefault(p, i)
    ordered = sorted(hull, key=first.__getitem__)
    return ordered if _area2(ordered) > 0 else ordered[::-1]


def _union_hull(points: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """`cv2.convexHull` of pyclipper's offset result.

    Clipper's union returns the (convex) polygon with positive area, ending at its top-most, then right-most vertex.
    """
    hull = integer_hull(points)
    if len(hull) < 3:
        return hull
    k = hull.index(min(hull, key=lambda p: (p[1], -p[0]))) + 1
    return hull[k:] + hull[:k]


def _component_hull(rows: Rows) -> list[tuple[int, int]]:
    """Hull of a component as `cv2.convexHull` returns it for its outer contour.

    The contour is traced from the first pixel in raster order (negative area); the hull has positive area and ends
    at that first pixel.
    """
    y, x0, x1 = (v.tolist() for v in rows)
    # monotone chain over (y, x): rows are sorted, so the left chain needs only the left ends (and the bottom-right
    # pixel), the right chain only the right ends (and the top-left one); the strict hull is unique, so this is
    # `_hull` of all ends, clockwise in (x, y) until swapped back and reversed
    left = _chain([*zip(y, x0, strict=True), (y[-1], x1[-1])])
    right = _chain([*zip(reversed(y), reversed(x1), strict=True), (y[0], x0[0])])
    hull = [(x, yy) for yy, x in left[:-1] + right[:-1]][::-1]
    if len(hull) < 3:  # a segment: `_hull` order, from its last point
        return integer_hull([*zip(x0, y, strict=True), *zip(x1, y, strict=True)])[::-1]
    k = hull.index((x0[0], y[0])) + 1
    return hull[k:] + hull[:k]


def _hulls(points: np.ndarray, count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The strict convex hulls of many closed curves at once: (vertices `[H, 2]` in curve order, how many per curve).

    `points` `[P, 2]` int64 holds the curves one after the other, `count` points each. Each curve must run from its
    first to its last point in (y, x) order and back without turning round, with positive area. Those two points are
    on the hull; between them a repeated, straight or reflex vertex is not, so all of these drop out together until
    none is left. A curve without area ends with fewer than 3 vertices.
    """
    row = np.repeat(np.arange(len(count)), count)
    while len(points):
        end = np.cumsum(count)
        first, last = (end - count)[count > 0], end[count > 0] - 1
        before = np.arange(-1, len(points) - 1)
        before[first] = last
        after = np.arange(1, len(points) + 1)
        after[last] = first
        dx, dy = (points - points[before]).T  # the edge into each vertex
        keep = (dx != 0) | (dy != 0)
        if keep.all():
            key = (points[:, 1] << 32) + points[:, 0]
            keep = dx * dy[after] - dy * dx[after] > 0
            keep |= key == np.repeat(np.minimum.reduceat(key, first), count[count > 0])
            keep |= key == np.repeat(np.maximum.reduceat(key, first), count[count > 0])
            if keep.all():
                break
        points, row = points[keep], row[keep]
        count = np.bincount(row, minlength=len(count))
    return points, count


def _padded(points: np.ndarray, count: np.ndarray, start: np.ndarray | int = 0) -> np.ndarray:
    """Flat hulls (`_hulls`, none empty) as `[N, max(count), 2]` float32 zero-padded rows, each from its `start` on."""
    k = np.arange(count.max())[None]
    size, begin = count[:, None], (np.cumsum(count) - count)[:, None]
    turned = (k + np.reshape(start, (-1, 1))) % size
    return np.where((k < size)[..., None], points[begin + turned], 0).astype(F32)


def _component_rects(comps: Sequence[Rows]) -> np.ndarray:
    """`min_area_rect` of every component's hull (`_component_hull`)."""
    y, x0, x1 = (np.concatenate(v) for v in zip(*comps, strict=True))
    rows = np.array([len(c[0]) for c in comps])
    # each component's outline: its right ends downwards, then its left ends upwards to the first pixel
    end = np.repeat(np.cumsum(rows), rows)
    k = np.arange(len(y))
    start = end - np.repeat(rows, rows)
    outline = np.empty((2 * len(y), 2), np.int64)
    outline[k + start] = np.stack((x1, y), 1)
    outline[start + 2 * end - 1 - k] = np.stack((x0, y), 1)
    points, count = _hulls(outline, 2 * rows)
    out = np.empty((len(comps), 5), F32)
    flat = count < 3  # a single pixel or a straight line of them
    if flat.any():
        out[flat] = min_area_rect([_component_hull(comps[i]) for i in np.flatnonzero(flat).tolist()])
    if not flat.all():
        out[~flat] = _rects(_padded(points[np.repeat(~flat, count)], count[~flat]), count[~flat])
    return out


def min_area_rect(hulls: Sequence[Sequence[tuple[int, int]]]) -> np.ndarray:
    """`cv2.minAreaRect` of hulls already in `cv2.convexHull` order: `[N, 5]` float32 (cx, cy, w, h, angle in deg).

    Hulls with fewer than 3 points give OpenCV's degenerate rectangles (size 0 or a segment).
    """
    out = np.zeros((len(hulls), 5), F32)
    idx = [i for i, h in enumerate(hulls) if len(h) > 2]
    for i, h in enumerate(hulls):
        if len(h) == 2:
            (ax, ay), (bx, by) = h
            dx, dy = float(F32(bx) - F32(ax)), float(F32(by) - F32(ay))
            angle = F32(math.atan2(dy, dx))
            out[i] = (F32((ax + bx) * F32(0.5)), F32((ay + by) * F32(0.5)), F32(math.sqrt(dx * dx + dy * dy)), 0, 0)
            out[i, 4] = F32(float(angle * F32(180)) / math.pi)
        elif len(h) == 1:
            out[i, :2] = h[0]
    if not idx:
        return out
    count = np.array([len(hulls[i]) for i in idx])
    out[idx] = _rects(_padded(np.array([p for i in idx for p in hulls[i]]), count), count)
    return out


def _rects(p: np.ndarray, count: np.ndarray) -> np.ndarray:  # noqa: PLR0915 - OpenCV rotatingCalipers, step by step
    """`min_area_rect` of hulls with at least 3 points: `p` `[M, N, 2]` float32, 0 past each one's `count`.

    Vectorised over the hulls; every step is OpenCV's `rotatingCalipers` operation in float32 (or double where OpenCV
    computes in double).
    """
    m, n = p.shape[:2]
    rows = np.arange(m)
    valid = np.arange(n)[None] < count[:, None]
    nxt = np.where(np.arange(n)[None] + 1 < count[:, None], np.arange(n)[None] + 1, 0)
    vect = np.where(valid[..., None], p[rows[:, None], nxt] - p, F32(0))  # float32 differences
    d64 = vect.astype(np.float64)
    with np.errstate(divide="ignore"):
        inv_len = (1.0 / np.sqrt(d64[..., 0] ** 2 + d64[..., 1] ** 2)).astype(F32)
    big = F32(np.inf)
    xs, ys = np.where(valid, p[..., 0], big), np.where(valid, p[..., 1], big)
    left, bottom = xs.argmin(1), ys.argmin(1)
    right = np.where(valid, p[..., 0], -big).argmax(1)
    top = np.where(valid, p[..., 1], -big).argmax(1)
    seq = np.stack([bottom, right, top, left], 1)
    # caliper j's edge vector rotated by -90 deg * j, and its unit base vector, for every hull edge (exact: only
    # sign flips and swaps of the same float32 values the loop would gather); flat, gathered by one index per caliper
    vx, vy = vect[..., 0], vect[..., 1]
    rot = np.stack([vect, np.stack([vy, -vx], -1), -vect, np.stack([-vy, vx], -1)], 2)  # [m, n, 4, 2]
    with np.errstate(invalid="ignore"):  # padding edges: 0 * inf, never gathered
        lx, ly = vx * inv_len, vy * inv_len
    base = np.stack([np.stack([lx, ly], -1), np.stack([ly, -lx], -1), -np.stack([lx, ly], -1)], 2)
    base = np.concatenate([base, np.stack([-ly, lx], -1)[:, :, None]], 2)  # [m, n, 4, 2]
    rot, base = rot.reshape(-1, 2), base.reshape(-1, 2)
    row0 = rows * n
    g = ((row0[:, None] + seq) * 4 + np.arange(4)).ravel()  # each caliper's edge, flat index into rot / base
    end, span = (row0 + count) * 4, count * 4
    pick = rows * 4
    steps = np.empty((n, m * 4), np.int64)  # g after each step (steps past a hull's size: unused)
    unit = np.empty((n, m, 2), F32)  # the main caliper's unit vector of each step
    for k in range(n):
        rv = rot[g].reshape(m, 4, 2)
        rvx, rvy = rv[..., 0], rv[..., 1]
        # firstVecIsRight(rot[j], rot[i]) for all pairs (`a < b` is OpenCV's `a + -b < 0` in float32), then its
        # main-caliper choice over j = 1, 2, 3, looked up from the six pairs it can read
        right = rvy[:, :, None] * rvx[:, None] < rvx[:, :, None] * rvy[:, None]  # [m, j, i]
        main = pick + _MAIN[right.reshape(m, 16) @ _PAIR_BITS]
        gm = g[main]
        unit[k] = base[gm]
        gm += 4
        g[main] = np.where(gm >= end, gm - span, gm)
        steps[k] = g
    qi = steps.reshape(n, m, 4) >> 2  # every step's rectangle at once, the same float32 operations as OpenCV's loop
    flat_x, flat_y = p[..., 0].ravel(), p[..., 1].ravel()
    qx, qy = flat_x[qi], flat_y[qi]
    base_a, base_b = unit[..., 0], unit[..., 1]
    width = (qx[..., 1] - qx[..., 3]) * base_a + (qy[..., 1] - qy[..., 3]) * base_b
    height = -(qx[..., 2] - qx[..., 0]) * base_b + (qy[..., 2] - qy[..., 0]) * base_a
    area = width * height
    # OpenCV keeps a step if `area <= minarea` (from FLT_MAX): the last step with the smallest such area
    area = np.where((np.arange(n)[:, None] < count) & (area <= np.finfo(F32).max), area, np.inf)
    last = n - 1 - area[::-1].argmin(0)
    found = np.isfinite(area[last, rows])
    a1, b1 = np.where(found, base_a[last, rows], F32(0)), np.where(found, base_b[last, rows], F32(0))
    width, height = np.where(found, width[last, rows], F32(0)), np.where(found, height[last, rows], F32(0))
    a2, b2 = -b1, a1
    p = p.reshape(-1, 2)
    pl = p[np.where(found, qi[last, rows, 3], row0)]
    pb = p[np.where(found, qi[last, rows, 0], row0)]
    c1 = a1 * pl[:, 0] + pl[:, 1] * b1
    c2 = a2 * pb[:, 0] + pb[:, 1] * b2
    idet = F32(1) / (a1 * b2 - a2 * b1)
    px = (c1 * b2 - c2 * b1) * idet
    py = (a1 * c2 - a2 * c1) * idet
    o1x, o1y, o2x, o2y = a1 * width, b1 * width, a2 * height, b2 * height
    o1 = (o1x.astype(np.float64), o1y.astype(np.float64))
    o2 = (o2x.astype(np.float64), o2y.astype(np.float64))
    angle = np.arctan2(o1[1], o1[0]).astype(F32)
    return np.stack(
        [
            px + (o1x + o2x) * F32(0.5),
            py + (o1y + o2y) * F32(0.5),
            np.sqrt(o1[0] ** 2 + o1[1] ** 2).astype(F32),
            np.sqrt(o2[0] ** 2 + o2[1] ** 2).astype(F32),
            ((angle * F32(180)).astype(np.float64) / math.pi).astype(F32),
        ],
        1,
    )


def box_points(rect: np.ndarray) -> np.ndarray:
    """`cv2.boxPoints` of `[N, 5]` rectangles -> `[N, 4, 2]` float32."""
    cx, cy, w, h, angle = rect.T
    rad = angle.astype(np.float64) * math.pi / 180.0
    b = np.cos(rad).astype(F32) * F32(0.5)
    a = np.sin(rad).astype(F32) * F32(0.5)
    p0 = np.stack([cx - a * h - b * w, cy + b * h - a * w], 1)
    p1 = np.stack([cx + a * h - b * w, cy - b * h - a * w], 1)
    c2 = np.stack([F32(2) * cx, F32(2) * cy], 1)
    return np.stack([p0, p1, c2 - p0, c2 - p1], 1)


def mini_boxes(rect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Upstream `get_mini_boxes`: corners `[N, 4, 2]` (top-left, top-right, bottom-right, bottom-left), short sides."""
    pts = box_points(rect)
    order = np.argsort(pts[..., 0], axis=1, kind="stable")
    pts = np.take_along_axis(pts, order[..., None], 1)
    swap_l = ~(pts[:, 1, 1] > pts[:, 0, 1])
    swap_r = ~(pts[:, 3, 1] > pts[:, 2, 1])
    i1, i4 = np.where(swap_l, 1, 0), np.where(swap_l, 0, 1)
    i2, i3 = np.where(swap_r, 3, 2), np.where(swap_r, 2, 3)
    r = np.arange(len(pts))
    box = np.stack([pts[r, i1], pts[r, i2], pts[r, i3], pts[r, i4]], 1)
    return box, np.minimum(rect[:, 2], rect[:, 3])


def _clip_line(w: int, h: int, p: list[int], q: list[int]) -> bool:
    """OpenCV `clipLine` (Cohen-Sutherland, integer results) of `p`, `q` to a `w` x `h` image, in place."""
    right, bottom = w - 1, h - 1
    x1, y1 = p
    x2, y2 = q
    c1 = (x1 < 0) + (x1 > right) * 2 + (y1 < 0) * 4 + (y1 > bottom) * 8
    c2 = (x2 < 0) + (x2 > right) * 2 + (y2 < 0) * 4 + (y2 > bottom) * 8
    if (c1 & c2) == 0 and (c1 | c2) != 0:
        if c1 & 12:
            a = 0 if c1 < 8 else bottom
            x1 += int(float(a - y1) * (x2 - x1) / (y2 - y1))
            y1 = a
            c1 = (x1 < 0) + (x1 > right) * 2
        if c2 & 12:
            a = 0 if c2 < 8 else bottom
            x2 += int(float(a - y2) * (x2 - x1) / (y2 - y1))
            y2 = a
            c2 = (x2 < 0) + (x2 > right) * 2
        if (c1 & c2) == 0 and (c1 | c2) != 0:
            if c1:
                a = 0 if c1 == 1 else right
                y1 += int(float(a - x1) * (y2 - y1) / (x2 - x1))
                x1 = a
                c1 = 0
            if c2:
                a = 0 if c2 == 1 else right
                y2 += int(float(a - x2) * (y2 - y1) / (x2 - x1))
                x2 = a
                c2 = 0
    p[:], q[:] = (x1, y1), (x2, y2)
    return (c1 | c2) == 0


def _outside(w: int, h: int, p: list[int], q: list[int]) -> bool:
    return not (0 <= p[0] < w and 0 <= q[0] < w and 0 <= p[1] < h and 0 <= q[1] < h)


def _line(mask: np.ndarray, p: tuple[int, int], q: tuple[int, int]) -> None:
    """OpenCV's 8-connected `Line` (clipped to the mask, drawn left to right)."""
    h, w = mask.shape
    a, b = list(p), list(q)
    if _outside(w, h, a, b) and not _clip_line(w, h, a, b):
        return
    (x0, y0), (x1, y1) = a, b
    if x1 < x0:
        x0, y0, x1, y1 = x1, y1, x0, y0
    dx, dy = x1 - x0, y1 - y0
    sy = 1 if dy >= 0 else -1
    dy = abs(dy)
    vert = dy > dx
    if vert:
        dx, dy = dy, dx
    # OpenCV steps `err = dx - 2 dy`, `err -= 2 dy` and `err += 2 dx` on a diagonal step (`err < 0`); the diagonal
    # steps before step i are then k(i) = (2 dy i + dx - 1) // (2 dx) in closed form
    if dy > _RUNS:  # steep minor drift: one array write
        i = np.arange(dx + 1)
        k = (2 * dy * i + dx - 1) // (2 * dx)
        if vert:
            mask[y0 + sy * i, x0 + k] = 1
        else:
            mask[y0 + sy * k, x0 + i] = 1
        return
    lo = 0  # k(i) == s on the run i = lo..hi: one slice write per run (text box edges: a few runs)
    for s in range(dy + 1):
        hi = dx if s == dy else (2 * dx * s + dx + 2 * dy) // (2 * dy) - 1
        if vert:
            r0, r1 = sorted((y0 + sy * lo, y0 + sy * hi))
            mask[r0 : r1 + 1, x0 + s] = 1
        else:
            mask[y0 + sy * s, x0 + lo : x0 + hi + 1] = 1
        lo = hi + 1


def _cdiv(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def fill_poly(mask: np.ndarray, poly: np.ndarray | Sequence[tuple[int, int]]) -> None:
    """`cv2.fillPoly(mask, [poly], 1)` of one integer polygon.

    OpenCV's outline lines (`CollectPolyEdges`) and scanline spans (`FillEdgeCollection`), both clipped to the mask.
    """
    h, w = mask.shape
    shift, half = 16, 1 << 15
    pts = [(int(x), int(y)) for x, y in poly]
    edges = []  # (y0, y1, x at y0 in 16.16 fixed point, dx per row)
    for (x0, y0), (x1, y1) in zip([pts[-1], *pts[:-1]], pts, strict=True):
        _line(mask, (x0, y0), (x1, y1))
        c0, c1 = [x0 << shift, y0], [x1 << shift, y1]
        t0, t1 = [x0, y0], [x1, y1]
        if _outside(w, h, t0, t1):
            _clip_line(w, h, t0, t1)
            if t0[1] != t1[1]:
                c0, c1 = [t0[0] << shift, t0[1]], [t1[0] << shift, t1[1]]
        else:
            c0[0] += half
            c1[0] += half
        if y0 == y1:
            continue
        dx = _cdiv(c1[0] - c0[0], c1[1] - c0[1])
        if y0 < y1:
            edges.append((y0, y1, c0[0] + (y0 - c0[1]) * dx, dx))
        else:
            edges.append((y1, y0, c1[0] + (y1 - c1[1]) * dx, dx))
    if len(edges) < 2:
        return
    for y in range(max(min(e[0] for e in edges), 0), min(max(e[1] for e in edges), h)):
        xs = sorted(x + (y - y0) * dx for y0, y1, x, dx in edges if y0 <= y < y1)
        for left, right in zip(xs[::2], xs[1::2], strict=False):
            a, b = left >> shift, right >> shift
            if a < w and b >= 0:
                mask[y, max(a, 0) : min(b, w - 1) + 1] = 1


def box_score(pred: np.ndarray, box: np.ndarray) -> float:
    """Upstream `box_score_fast`: mean of `pred` inside the filled, truncated box."""
    h, w = pred.shape
    xs, ys = box[:, 0].tolist(), box[:, 1].tolist()  # float32 values as Python floats, exactly
    xmin = max(0, min(math.floor(min(xs)), w - 1))
    xmax = max(0, min(math.ceil(max(xs)), w - 1))
    ymin = max(0, min(math.floor(min(ys)), h - 1))
    ymax = max(0, min(math.ceil(max(ys)), h - 1))
    # upstream's float32 `box - [xmin, ymin]` truncated: exact in float64 too (an integer xmin <= x, or 0)
    poly = [(int(x - xmin), int(y - ymin)) for x, y in zip(xs, ys, strict=True)]
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = poly
    rect = (y0 == y1 and x1 == x2 and y2 == y3 and x3 == x0) or (x0 == x1 and y1 == y2 and x2 == x3 and y3 == y0)
    if rect and min(x0, x2, y0, y2) >= 0 and max(x0, x2) <= xmax - xmin and max(y0, y2) <= ymax - ymin:
        # axis-aligned rectangle inside the mask: its fill is the closed box, gathered in the masked gather's order
        left, top = min(x0, x2) + xmin, min(y0, y2) + ymin
        sel = pred[top : max(y0, y2) + ymin + 1, left : max(x0, x2) + xmin + 1].ravel()
    else:
        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), np.uint8)
        fill_poly(mask, poly)
        sel = pred[ymin : ymax + 1, xmin : xmax + 1][mask.view(bool)]
    return float(sel.sum(dtype=np.float64) / sel.size) if sel.size else 0.0


def _round(v: float) -> int:
    return int(v - 0.5) if v < 0 else int(v + 0.5)  # Clipper Round: half away from zero, then truncate


def _arc_step(delta: float) -> tuple[float, float, float]:
    """Clipper's round join: (sin, cos) of the angle between two arc points and the steps per radian."""
    y = min(ARC_TOLERANCE, abs(delta) * ARC_TOLERANCE)
    steps = math.pi / math.acos(1 - y / abs(delta))
    steps = min(steps, abs(delta) * math.pi)
    return math.sin(2 * math.pi / steps), math.cos(2 * math.pi / steps), steps / (2 * math.pi)


def offset_round(  # noqa: C901 - Clipper ClipperOffset.DoOffset (round joins), step by step
    path: Sequence[tuple[int, int]], delta: float
) -> list[tuple[int, int]]:
    """Clipper 6.4.2 `ClipperOffset` of one closed polygon, round joins, before its final union (`delta > 0`)."""
    src = [path[0]]
    for p in path[1:]:
        if p != src[-1]:
            src.append(p)
    while len(src) > 1 and src[-1] == src[0]:
        src.pop()
    if len(src) < 3:
        return []
    if _area2(src) < 0:  # FixOrientations: Clipper's Orientation() of the (only) path must hold
        src.reverse()
    sin, cos, per_rad = _arc_step(delta)
    n = len(src)
    normals = []
    for j in range(n):
        (ax, ay), (bx, by) = src[j], src[(j + 1) % n]
        dx, dy = float(bx - ax), float(by - ay)
        f = 1.0 / math.sqrt(dx * dx + dy * dy)
        normals.append((dy * f, -dx * f))
    out: list[tuple[int, int]] = []
    k = n - 1
    for j in range(n):
        (kx, ky), (jx, jy) = normals[k], normals[j]
        sx, sy = src[j]
        sin_a = kx * jy - jx * ky
        if abs(sin_a * delta) < 1.0 and kx * jx + jy * ky > 0:
            out.append((_round(sx + kx * delta), _round(sy + ky * delta)))
            continue  # upstream returns before `k = j`
        sin_a = max(-1.0, min(1.0, sin_a))
        if sin_a * delta < 0:
            out += [
                (_round(sx + kx * delta), _round(sy + ky * delta)),
                (sx, sy),
                (_round(sx + jx * delta), _round(sy + jy * delta)),
            ]
        else:
            a = math.atan2(sin_a, kx * jx + ky * jy)
            count = max(_round(per_rad * abs(a)), 1)
            x, yy = kx, ky
            for _ in range(count):
                out.append((_round(sx + x * delta), _round(sy + yy * delta)))
                x, yy = x * cos - sin * yy, x * sin + yy * cos
            out.append((_round(sx + jx * delta), _round(sy + jy * delta)))
        k = j
    return out


def _grown_rects(path: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """`min_area_rect` of integer quads `[N, 4, 2]` grown by `delta` `[N]` (`_union_hull(offset_round(...))`)."""
    x, y = path[..., 0], path[..., 1]
    area2 = (x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(1)
    src = np.where((area2 < 0)[:, None, None], path[:, ::-1], path)  # Clipper's orientation
    d = (np.roll(src, -1, 1) - src).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):  # a repeated corner: scalar below
        f = 1.0 / np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1])
        jx, jy = d[..., 1] * f, -d[..., 0] * f  # unit normals of the edges out of each corner, and into it
        kx, ky = np.roll(jx, 1, 1), np.roll(jy, 1, 1)
        sin_a, cos_a = kx * jy - jx * ky, kx * jx + ky * jy
        by = delta[:, None]
        # `offset_round`'s arc at every corner: anything else (a flat, reflex or repeated corner) goes there
        arcs = ((sin_a > 0) & ~((np.abs(sin_a * by) < 1.0) & (cos_a > 0))).all(1)
    out = np.empty((len(path), 5), F32)
    if not arcs.all():
        rest = zip(path[~arcs].tolist(), delta[~arcs].tolist(), strict=True)
        out[~arcs] = min_area_rect([_union_hull(offset_round([(x, y) for x, y in p], r)) for p, r in rest])
    if not arcs.any():
        return out
    src, by, jx, jy, kx, ky = src[arcs], by[arcs], jx[arcs], jy[arcs], kx[arcs], ky[arcs]
    turn = [_arc_step(v) for v in by[:, 0].tolist()]
    sin, cos, per_rad = (np.array(v)[:, None] for v in zip(*turn, strict=True))
    angle = [math.atan2(s, c) for s, c in zip(sin_a[arcs].clip(-1, 1).ravel(), cos_a[arcs].ravel(), strict=True)]
    steps = np.maximum(_rounds(per_rad * np.reshape(angle, (*by.shape[:1], 4))), 1)
    at = np.empty((len(src), 4, int(steps.max()) + 1, 2), np.int64)
    used = np.arange(at.shape[2]) <= steps[..., None]
    px, py, vx, vy = src[..., 0], src[..., 1], kx, ky
    for i in range(at.shape[2]):
        last = i == steps
        ux, uy = np.where(last, jx, vx), np.where(last, jy, vy)
        at[:, :, i, 0], at[:, :, i, 1] = _rounds(px + ux * by), _rounds(py + uy * by)
        vx, vy = vx * cos - sin * vy, vx * sin + vy * cos
    points, count = _hulls(at[used], used.sum((1, 2)))
    # Clipper's union ends at the top-most, then right-most vertex
    start = np.cumsum(count) - count
    row = np.repeat(np.arange(len(count)), count)
    order = np.lexsort((-points[:, 0], points[:, 1], row))
    out[arcs] = _rects(_padded(points, count, order[start] - start + 1), count)
    return out


def _rounds(v: np.ndarray) -> np.ndarray:
    """`_round` of an array."""
    return np.where(v < 0, v - 0.5, v + 0.5).astype(np.int64)


def _area_length(box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`cv2.contourArea` and closed `cv2.arcLength` of `[N, 4, 2]` float32 quads, each summed corner by corner."""
    prev = np.roll(box, 1, 1)
    d = box - prev  # float32 sides, float32 lengths
    side = np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1]).astype(np.float64)
    b, p = box.astype(np.float64), prev.astype(np.float64)
    t = p[..., 0] * b[..., 1] - p[..., 1] * b[..., 0]  # exact float32 products
    area = np.abs((((t[:, 0] + t[:, 1]) + t[:, 2]) + t[:, 3]) * 0.5)
    return area, ((side[:, 0] + side[:, 1]) + side[:, 2]) + side[:, 3]


def boxes_from_rows(  # noqa: PLR0913 - DBPostProcess settings
    pred: np.ndarray,
    comps: Sequence[Rows],
    size: tuple[int, int],
    *,
    box_thresh: float,
    unclip_ratio: float,
    max_candidates: int,
    min_size: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Upstream `boxes_from_bitmap`: int16 quads `[N, 4, 2]` in `size` (h, w) pixels and their float scores `[N]`."""
    comps = comps[:max_candidates]
    if not comps:
        return np.zeros((0, 4, 2), np.int16), np.zeros(0)
    box, sside = mini_boxes(_component_rects(comps))
    box = box[sside >= min_size]
    scores = np.array([box_score(pred, b) for b in box])
    keep = ~(box_thresh > scores)
    if not keep.any():
        return np.zeros((0, 4, 2), np.int16), np.zeros(0)
    box, scores = box[keep], scores[keep]
    area, length = _area_length(box)
    # pyclipper truncates float coordinates
    box2, sside2 = mini_boxes(_grown_rects(box.astype(np.int64), area * unclip_ratio / length))
    h, w = pred.shape
    dest_h, dest_w = size
    ok = sside2 >= min_size + 2
    scale = np.array([dest_w / w, dest_h / h])
    scaled = box2.astype(np.float64) * scale  # upstream's image size is a float64 array: float64 scaling
    final = np.clip(np.round(scaled), 0, [dest_w, dest_h]).astype(np.int16)
    return final[ok], scores[ok]
