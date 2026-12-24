"""Cellpose-SAM's pre- and post-processing in NumPy (`model.py` has the PyTorch one these follow, step by step).

Normalisation, the taper, the mask clustering of the followed flows, the flow quality check, hole filling and the
instances; no torch. Label maps are int64 `[H, W]`.
"""

from __future__ import annotations

import numpy as np

from .params import (
    FILL_CHUNK,
    GROW_MIN,
    MAX_SIZE_FRACTION,
    QC_FLOAT64_MAX,
    SEED_MIN,
    TILE,
    Params,
)

I64_MAX = np.iinfo(np.int64).max


def normalize(image: np.ndarray) -> np.ndarray:
    """`[3, H, W]` in `[0, 1]` -> each channel to its 1st / 99th percentile (upstream `normalize_img`), float32."""
    x = image.astype(np.float32)
    if (x[0] == x[1]).all() and (x[0] == x[2]).all():  # gray: upstream's 1-channel input
        x = np.concatenate([x[:1], np.zeros_like(x[1:])])
    h, w = x.shape[-2:]
    s = x[:, :: max(1, h // 224), :: max(1, w // 224)] if h * w > 224**3 else x
    lo, hi = (np.array([np.quantile(c.ravel(), [0.01, 0.99]) for c in s], np.float32).T)[..., None, None]
    return np.where(hi - lo > 1e-3 / 255, (x - lo) / np.where(hi > lo, hi - lo, 1), 0.0).astype(np.float32)


def taper() -> np.ndarray:
    """Upstream `_taper_mask(256, 256)`: `[256, 256]` float32."""
    xm = np.abs(np.arange(TILE, dtype=np.float64) - (TILE - 1) / 2)
    m = 1 / (1 + np.exp((xm - (TILE / 2 - 20)) / 7.5))
    return (m[:, None] * m[None]).astype(np.float32)


def renumber(m: np.ndarray) -> np.ndarray:
    """Labels `1 .. K` for the nonzero labels of `m` in raster order of first appearance (`fastremap.renumber`)."""
    u, first, inv = np.unique(m.reshape(-1), return_index=True, return_inverse=True)
    zero = u[0] == 0
    first = first.astype(np.int64)
    if zero:
        first[0] = -1  # background stays 0
    rank = first.argsort().argsort()
    out = rank[inv.reshape(-1)] if zero else rank[inv.reshape(-1)] + 1
    return out.reshape(m.shape)


def drop(m: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """`m` without the labels where `bad` `[K + 1]` is true, renumbered."""
    bad = bad.copy()
    bad[0] = False
    return renumber(np.where(bad[m], 0, m))


def _pool_max(a: np.ndarray, k: int) -> np.ndarray:
    """`max_pool2d(a, k, stride 1, padding k // 2)` over the last two axes (the pad never wins: -inf)."""
    r = k // 2
    out = a
    for axis in (-2, -1):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        p = np.pad(out, pad, constant_values=-np.inf)
        n = out.shape[axis]
        out = np.max([np.take(p, np.arange(i, i + n), axis=axis) for i in range(k)], axis=0)
    return out


def cluster(end: np.ndarray, yx: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Upstream `get_masks_torch`: end points `[2, N]` of the pixels `yx` -> label map `[H, W]` int64."""
    h, w = shape
    r = 20  # fixed: upstream rpad
    big_h, big_w = h + 2 * r, w + 2 * r
    py = np.clip(end[0].astype(np.int64) + r, 0, h + r - 1)
    px = np.clip(end[1].astype(np.int64) + r, 0, w + r - 1)
    flat = py * big_w + px
    hist = np.bincount(flat, minlength=big_h * big_w).reshape(big_h, big_w)
    hf = hist.astype(np.float32 if flat.size < 1 << 24 else np.float64)
    seeds = np.argwhere((hf == _pool_max(hf, 5)) & (hist > SEED_MIN))
    m = np.zeros(h * w, np.int64)
    if len(seeds) == 0:
        return m.reshape(h, w)
    seeds = seeds[np.argsort(hist[seeds[:, 0], seeds[:, 1]], kind="stable")]
    off = np.arange(-5, 6)
    win = (seeds[:, 0, None, None] + off[:, None]) * big_w + seeds[:, 1, None, None] + off
    grow = hist.reshape(-1)[win] > GROW_MIN
    sm = np.zeros(grow.shape, np.float32)
    sm[:, 5, 5] = 1
    for _ in range(5):
        sm = _pool_max(sm, 3) * grow
    i, iy, ix = np.nonzero(sm)
    pos = (seeds[i, 0] + iy - 5) * big_w + seeds[i, 1] + ix - 5
    lut = np.zeros(big_h * big_w, np.int64)
    lut[pos] = i + 1  # `i` ascends: of several seeds on a cell the last (largest) one stays
    m[yx[:, 0] * w + yx[:, 1]] = lut[flat]
    m = m.reshape(h, w)
    return drop(m, np.bincount(m.reshape(-1)) > h * w * MAX_SIZE_FRACTION)


def _extent(lab: np.ndarray, v: np.ndarray, k: int, reduce: str) -> np.ndarray:
    if reduce == "amin":
        out = np.full(k + 1, I64_MAX, np.int64)
        np.minimum.at(out, lab, v)
    else:
        out = np.full(k + 1, -1, np.int64)
        np.maximum.at(out, lab, v)
    return out


def flow_qc(m: np.ndarray, dp: np.ndarray, threshold: float) -> np.ndarray:
    """Upstream `remove_bad_flow_masks`: drop the masks of `m` (labels `1 .. K`) whose flows disagree with `dp`."""
    w = m.shape[1]
    k = int(m.max())
    mp = np.pad(m, 1)
    wp = w + 2
    y, x = np.nonzero(mp)
    lab = mp[y, x]
    centre = y * wp + x
    oy = np.array([0, -1, 1, 0, 0, -1, -1, 1, 1])
    ox = np.array([0, 0, 0, -1, 1, -1, 1, -1, 1])
    nb = (y + oy[:, None]) * wp + x + ox[:, None]  # [9, P]
    same = mp.reshape(-1)[nb] == lab
    y0, x0 = _extent(lab, y, k, "amin"), _extent(lab, x, k, "amin")
    y1, x1 = _extent(lab, y, k, "amax"), _extent(lab, x, k, "amax")
    cnt = np.maximum(np.bincount(lab, minlength=k + 1), 1)
    ly, lx = y - y0[lab], x - x0[lab]
    my = np.round(np.bincount(lab, weights=ly, minlength=k + 1) / cnt).astype(np.int64)
    mx = np.round(np.bincount(lab, weights=lx, minlength=k + 1) / cnt).astype(np.int64)
    d = (ly - my[lab]) ** 2 + (lx - mx[lab]) ** 2  # the mean pixel, else the first nearest one
    meds = _extent(lab, d * mp.size + centre, k, "amin")[1:] % mp.size
    niter = 2 * int(((y1 - y0 + 1) + (x1 - x0 + 1) + 2)[1:].max())
    dtype = np.float32 if mp.size > QC_FLOAT64_MAX else np.float64
    t = np.zeros(mp.size, dtype)
    wn = same.astype(dtype)
    for _ in range(niter):
        t[meds] += 1
        t[centre] = (t[nb] * wn).sum(0) / 9
    g = t[nb[1:5]] * wn[1:5]  # a touching cell counts as background (upstream v4.3)
    mu = np.stack([g[1] - g[0], g[3] - g[2]]).astype(np.float64)
    mu = mu / (1e-60 + np.sqrt((mu**2).sum(0)))
    err = ((mu - (dp[:, y - 1, x - 1] / 5.0).astype(np.float64)) ** 2).sum(0)
    merr = np.bincount(lab, weights=err, minlength=k + 1) / cnt
    return drop(m, merr > threshold)


def small(m: np.ndarray, min_size: int) -> np.ndarray:
    """`m` without the masks of fewer than `min_size` pixels."""
    return drop(m, np.bincount(m.reshape(-1)) < min_size)


def _holes(
    mp: np.ndarray, labels: np.ndarray, top: np.ndarray, left: np.ndarray, size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Holes of `labels` in crops of `mp` at `top`, `left` of `size` (each its box + 1 px): label, row, column each."""
    rows = top[:, None] + np.arange(size[0])
    cols = left[:, None] + np.arange(size[1])
    free = mp[rows[:, :, None], cols[:, None, :]] != labels[:, None, None]
    reach = np.zeros_like(free)
    reach[:, [0, -1]] = True
    reach[:, :, [0, -1]] = True
    n = -1
    while True:  # 4-connected flood fill of the non-mask pixels from the crop border
        for _ in range(16):
            grown = reach.copy()
            grown[:, 1:] |= reach[:, :-1]
            grown[:, :-1] |= reach[:, 1:]
            grown[:, :, 1:] |= reach[:, :, :-1]
            grown[:, :, :-1] |= reach[:, :, 1:]
            reach = grown & free
        now = int(reach.sum())
        if now == n:
            break
        n = now
    b, iy, ix = np.nonzero(free & ~reach)
    return labels[b], rows[b, iy], cols[b, ix]


def fill_holes(m: np.ndarray) -> np.ndarray:
    """Upstream's `fill_voids.fill` pass over the masks of `m` (labels `1 .. K`), in label order.

    The non-mask pixels of each mask's box that are not 4-connected to the box border become that mask; a later
    mask overwrites an earlier one.
    """
    h, w = m.shape
    k = int(m.max())
    y, x = np.nonzero(m)
    lab = m[y, x]
    top, left = _extent(lab, y, k, "amin")[1:], _extent(lab, x, k, "amin")[1:]
    bh = _extent(lab, y, k, "amax")[1:] - top + 3  # the box + 1 px on each side
    bw = _extent(lab, x, k, "amax")[1:] - left + 3
    pad = int(np.maximum(bh, bw).max())
    mp = np.pad(m, pad)
    top, left = top - 1 + pad, left - 1 + pad
    area = bh * bw
    order = area.argsort(kind="stable")
    sizes = area.tolist()
    parts = []
    i = 0
    while i < k:  # chunks of similar boxes, each at most FILL_CHUNK crop pixels
        j = i + max(1, FILL_CHUNK // sizes[order[i]])
        c = order[i:j]
        hc, wc = int(bh[c].max()), int(bw[c].max())
        if len(c) * hc * wc > FILL_CHUNK and len(c) > 1:  # later boxes are larger: fewer per chunk
            j = i + max(1, FILL_CHUNK // (hc * wc))
            c = c[: j - i]
            hc, wc = int(bh[c].max()), int(bw[c].max())
        parts.append(_holes(mp, c + 1, top[c], left[c], (hc, wc)))
        i = j
    hl, hy, hx = (np.concatenate(t) for t in zip(*parts, strict=True))
    flat = (hy - pad) * w + hx - pad
    owner = m.reshape(-1)[flat]
    hit = owner > hl  # a hole holds pixels of a later mask: that mask's own fill sees the overwritten map
    first = int(owner[hit].min()) if bool(hit.any()) else k + 1
    keep = hl < first  # the holes until then are disjoint or nested: the later mask wins
    win = np.zeros(h * w, np.int64)
    np.maximum.at(win, flat[keep], hl[keep])
    out = np.where(win.reshape(h, w) > 0, win.reshape(h, w), m)
    if first <= k:  # rare (nested masks): the remaining masks one by one, as upstream
        mp = np.pad(out, pad)
        for i in range(first, k + 1):
            _, ry, rx = _holes(mp, np.array([i]), top[i - 1 : i], left[i - 1 : i], (int(bh[i - 1]), int(bw[i - 1])))
            mp[ry, rx] = i
        out = mp[pad : pad + h, pad : pad + w]
    return out


def clean(m: np.ndarray, dp: np.ndarray, p: Params) -> np.ndarray:
    """The clustered label map `m` after the flow check, the size filter and hole filling (`model.masks`)."""
    if p.flow_threshold > 0 and int(m.max()) > 0:
        m = flow_qc(m, dp, p.flow_threshold)
    if p.min_size > 0:
        m = small(m, p.min_size)
    if int(m.max()) > 0:
        m = fill_holes(m)
    if p.min_size > 0:
        m = small(m, p.min_size)
    return m


def instances(m: np.ndarray, prob: np.ndarray, score_threshold: float) -> dict[str, np.ndarray]:
    """The masks of the label map `m` as instances, best mean cell probability first; `label_map` in that order."""
    k = int(m.max())
    if k == 0:
        return {
            "boxes": np.zeros((0, 4), np.float32),
            "scores": np.zeros(0, np.float32),
            "labels": np.zeros(0, np.int64),
            "label_map": m.astype(np.int32),
        }
    y, x = np.nonzero(m)
    lab = m[y, x]
    cnt = np.bincount(lab, minlength=k + 1)[1:]
    sig = 1 / (1 + np.exp(-prob[y, x].astype(np.float64)))
    score = (np.bincount(lab, weights=sig, minlength=k + 1)[1:] / cnt).astype(np.float32)
    boxes = np.stack(
        [
            _extent(lab, x, k, "amin")[1:],
            _extent(lab, y, k, "amin")[1:],
            _extent(lab, x, k, "amax")[1:] + 1,
            _extent(lab, y, k, "amax")[1:] + 1,
        ],
        1,
    ).astype(np.float32)
    order = np.argsort(-score, kind="stable")
    order = order[score[order] >= score_threshold]
    rank = np.zeros(k + 1, np.int32)
    rank[order + 1] = np.arange(1, len(order) + 1, dtype=np.int32)
    return {
        "boxes": boxes[order],
        "scores": score[order],
        "labels": np.zeros(len(order), np.int64),
        "label_map": rank[m],
    }
