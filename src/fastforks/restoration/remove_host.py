"""`remove_objects` on NumPy arrays, for array runners (MLX models from a warm conversion cache): no PyTorch import.

The same algorithm as `remove.py`, step for step: the clip, the holes, the flow chains and the composed frames are
NumPy arrays on the host; only the two networks (flow, LaMa) run on the GPU of the array runners. The torch operators
the torch version uses are reproduced bit for bit: `grid_sample` (bilinear and nearest, zeros, `align_corners=True`),
bilinear `interpolate` with and without antialiasing (`shared.mlx_resize`), nearest `interpolate`, `avg_pool2d` with
`ceil_mode`, `adaptive_max_pool2d` and `max_pool2d` on masks, and `norm`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.shared import mlx_resize

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from fastforks.flow._api import FlowModel
    from fastforks.restoration._api import RestorationModel
    from fastforks.restoration.remove import _Progress

_F32 = np.float32
_BATCH = 8  # frame pairs per flow call, frames per LaMa call
_KEYFRAMES = 16  # most LaMa keyframes before the last per-frame pass
_LEFT = 0.01  # stop adding keyframes when no frame has more than this share of the largest hole unfilled
_CHECK = (_F32(1.0), _F32(0.05))  # forward-backward check: |f + b| < 1 px + 5 % of the flow length (working pixels)
_CACHED = 8  # frames per cache (known pixels, source frames)
_EPS = _F32(1e-6)
_NEAR = _F32(1e-4)


def dilate(hole: np.ndarray, radius: int) -> np.ndarray:
    """`[T, H, W]` bool `hole` grown by `radius` pixels (a `(2 * radius + 1)` square: `max_pool2d(k, 1, radius)`)."""
    out = hole
    for axis in (1, 2):
        n = out.shape[axis]
        pad = [(0, 0)] * 3
        pad[axis] = (radius, radius)
        p = np.pad(out, pad)
        grown = np.zeros_like(out)
        for k in range(2 * radius + 1):
            grown |= p[:, k : k + n] if axis == 1 else p[:, :, k : k + n]
        out = grown
    return out


def pooled(hole: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`hole` `[T, H, W]` at the working `size`: a pixel is hole if any input pixel it covers is (adaptive max pool)."""
    h, w = hole.shape[-2:]
    out = np.empty((len(hole), *size), dtype=bool)
    rows = [(i * h // size[0], -(-(i + 1) * h // size[0])) for i in range(size[0])]
    cols = [(j * w // size[1], -(-(j + 1) * w // size[1])) for j in range(size[1])]
    for i, (r0, r1) in enumerate(rows):
        band = hole[:, r0:r1].any(1)
        for j, (c0, c1) in enumerate(cols):
            out[:, i, j] = band[:, c0:c1].any(1)
    return out


def sample(x: np.ndarray, xy: np.ndarray, mode: str) -> np.ndarray:
    """`x` `[C, h, w]` at pixel positions `xy` `[2, ...]` (pixel centres at integers; zeros outside) as float32.

    `F.grid_sample(..., mode, padding_mode="zeros", align_corners=True)` on the normalised positions, bit for bit
    (the positions may be any set of pixels, each is computed alone). `x` may be uint8.
    """
    c, h, w = x.shape
    flat = x.reshape(c, h * w)
    gx = xy[0] * _F32(2) / _F32(max(w - 1, 1)) - _F32(1)
    gy = xy[1] * _F32(2) / _F32(max(h - 1, 1)) - _F32(1)
    ix = (gx + _F32(1)) * _F32((w - 1) / 2)
    iy = (gy + _F32(1)) * _F32((h - 1) / 2)
    if mode == "nearest":
        ix, iy = np.rint(ix), np.rint(iy)
        inside = (ix >= 0) & (ix <= w - 1) & (iy >= 0) & (iy <= h - 1)
        at = np.clip(iy, 0, h - 1).astype(np.int64) * w + np.clip(ix, 0, w - 1).astype(np.int64)
        return np.where(inside, flat[:, at], _F32(0)).astype(np.float32, copy=False)
    x0, y0 = np.floor(ix), np.floor(iy)
    x1, y1 = x0 + 1, y0 + 1

    def tap(xx: np.ndarray, yy: np.ndarray, weight: np.ndarray) -> np.ndarray:
        inside = (xx >= 0) & (xx <= w - 1) & (yy >= 0) & (yy <= h - 1)
        at = np.clip(yy, 0, h - 1).astype(np.int64) * w + np.clip(xx, 0, w - 1).astype(np.int64)
        return np.where(inside, flat[:, at].astype(np.float32, copy=False) * weight, _F32(0))

    nw, ne = (x1 - ix) * (y1 - iy), (ix - x0) * (y1 - iy)
    sw, se = (x1 - ix) * (iy - y0), (ix - x0) * (iy - y0)
    return ((tap(x0, y0, nw) + tap(x1, y0, ne)) + tap(x0, y1, sw)) + tap(x1, y1, se)


def _pool2(x: np.ndarray) -> np.ndarray:
    """`F.avg_pool2d(x, 2, ceil_mode=True)` of `[N, C, h, w]`: windows cut at the border divide by their own size."""
    n, c, h, w = x.shape
    oh, ow = -(-h // 2), -(-w // 2)
    p = np.zeros((n, c, 2 * oh, 2 * ow), np.float32)
    p[..., :h, :w] = x
    total = ((p[..., 0::2, 0::2] + p[..., 0::2, 1::2]) + p[..., 1::2, 0::2]) + p[..., 1::2, 1::2]
    rows = np.minimum(2, h - 2 * np.arange(oh))
    cols = np.minimum(2, w - 2 * np.arange(ow))
    return total / (rows[:, None] * cols[None, :]).astype(np.float32)


def _bilinear(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`F.interpolate(x, size, mode="bilinear", align_corners=False)` of a float32 `[N, C, h, w]` array."""
    from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

    return np.array(mlx_resize.bilinear(mx.array(x), size))


def _antialiased(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`F.interpolate(x, size, mode="bilinear", antialias=True, align_corners=False)` of a float32 `[N, C, h, w]`."""
    from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

    return np.array(mlx_resize.antialias_bilinear(mx.array(x), size))


def _nearest_index(n_in: int, n_out: int) -> np.ndarray:
    """The source index of each output position of torch's `mode="nearest"` interpolation of one axis."""
    i = np.arange(n_out)
    if n_in == n_out:
        return i
    if n_out == 2 * n_in:
        return i >> 1
    scale = _F32(n_in) / _F32(n_out)
    return np.minimum(np.floor(i.astype(np.float32) * scale).astype(np.int64), n_in - 1)


def _nearest(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`F.interpolate(x, size, mode="nearest")` of `[..., h, w]`."""
    return x[..., _nearest_index(x.shape[-2], size[0])[:, None], _nearest_index(x.shape[-1], size[1])[None, :]]


def _norm(f: np.ndarray) -> np.ndarray:
    """`f.norm(dim=0)` of `[2, h, w]`."""
    return np.sqrt(f[0] * f[0] + f[1] * f[1])


def resize(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """uint8 `[N, 3, H, W]` -> float32 `[N, 3, h, w]` in `[0, 1]`."""
    y = x.astype(np.float32) / _F32(255)
    if y.shape[-2:] == size:
        return y
    return np.clip(_antialiased(y, size), 0, 1)


def complete(flow: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Replace the flow inside `hole` by the surrounding flow (push-pull: masked averages over a pyramid)."""
    if not hole.any():
        return flow
    wt = (~hole)[:, None].astype(np.float32)
    levels = [(flow * wt, wt)]
    while min(levels[-1][1].shape[-2:]) > 1:
        v, c = levels[-1]
        levels.append((_pool2(v), _pool2(c)))
    est = levels[-1][0] / np.maximum(levels[-1][1], _EPS)
    for v, c in reversed(levels[:-1]):
        up = _bilinear(est, v.shape[-2:])
        a = np.minimum(c, _F32(1))
        est = (v / np.maximum(c, _EPS)) * a + up * (_F32(1) - a)
    return np.where(hole[:, None], est, flow)


def flows(
    flow: FlowModel, video: np.ndarray, hole: np.ndarray, size: tuple[int, int], tick: _Progress
) -> tuple[np.ndarray, np.ndarray]:
    """Forward `[T - 1, 2, h, w]` (t -> t + 1) and backward (t + 1 -> t) flow at `size`, completed inside the holes.

    `video` `[T, 3, H, W]` uint8 and `hole` `[T, h, w]`; `_BATCH` pairs at a time.
    """
    t = len(video)
    out: list[np.ndarray] = []
    for i in range(0, t - 1, _BATCH):
        n = min(i + _BATCH, t - 1) - i
        small = resize(video[i : i + n + 1], size)
        a, b = small[:-1], small[1:]
        both = np.asarray(flow(_nhwc(a, b), _nhwc(b, a), outputs="numpy").flow)  # ty: ignore[unknown-argument]
        both = both[None] if both.ndim == 3 else both  # noqa: PLR2004
        if not out:
            out = [np.empty((t - 1, *both.shape[1:]), both.dtype) for _ in range(2)]
        out[0][i : i + n] = complete(both[:n], hole[i : i + n])
        out[1][i : i + n] = complete(both[n:], hole[i + 1 : i + n + 1])
        tick(n)
    return out[0], out[1]


def _nhwc(*parts: np.ndarray) -> np.ndarray:
    """The `[N, 3, h, w]` arrays one after the other as one contiguous `[sum N, h, w, 3]` array."""
    return np.ascontiguousarray(np.concatenate(parts).transpose(0, 2, 3, 1))


def sweep(
    known: Callable[[int], np.ndarray],
    to_prev: np.ndarray,
    back: np.ndarray,
    order: int,
    *,
    start: int,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Follow the flow chains in one time direction to the nearest frame where each pixel is known.

    `order=1`: from earlier frames (`to_prev[t - 1]` maps frame t to t - 1, `back[t - 1]` the reverse), frames `start`
    to the end; `order=-1`: from later frames, `start` down to 0. Frame `start` must be the first frame or known
    everywhere (the chains end there). Yields `(i, source, position, hops)` of frame i: the source frame `[h, w]`
    (-1: none), the source position `[2, h, w]` and the hops `[h, w]`.
    """
    t, (h, w) = len(to_prev) + 1, to_prev.shape[-2:]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    grid = np.stack((xx, yy)).astype(np.float32)
    flat_grid = grid.reshape(2, -1)
    steps = range(start, t) if order == 1 else range(start, -1, -1)
    prev = None
    for i in steps:
        kn = known(i)
        src = np.where(kn, i, -1)
        xy = grid.copy()
        hops = np.zeros((h, w), np.float32)
        if prev is not None:
            p, psrc, pxy, phops = prev
            at = np.flatnonzero(~kn)  # only the pixels that are not known take a source; each is computed alone
            f = to_prev[min(i, p)].reshape(2, -1)[:, at]  # frame i -> frame prev
            q = flat_grid[:, at] + f
            b = sample(back[min(i, p)], q, "bilinear")  # frame prev -> frame i, at q
            err = _norm(f + b)
            ok = err < _CHECK[0] + _CHECK[1] * (_norm(f) + _norm(b))
            ok &= (q[0] >= 0) & (q[0] <= w - 1) & (q[1] >= 0) & (q[1] <= h - 1)
            fsrc = psrc[None].astype(np.float32)
            near = sample(fsrc, q, "nearest")[0].astype(np.int64)
            lin = sample(fsrc, q, "bilinear")[0]
            whole = np.abs(lin - near.astype(np.float32)) < _NEAR  # all four neighbours share the source
            pos = np.where(whole, sample(pxy, q, "bilinear"), sample(pxy, q, "nearest"))
            take = ok & (near >= 0)
            put = at[take]
            src.reshape(-1)[put] = near[take]
            xy.reshape(2, -1)[:, put] = pos[:, take]
            hops.reshape(-1)[put] = sample(phops[None], q[:, take], "nearest")[0] + _F32(1)
        prev = (i, src, xy, hops)
        yield i, src, xy, hops


def upsample(
    src: np.ndarray, xy: np.ndarray, hops: np.ndarray, size: tuple[int, int], full: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The chain fields of one frame (`[h, w]`, `[2, h, w]`, `[h, w]`) at the input size (positions in input pixels)."""
    if size == full:
        return src, xy, hops
    (h, w), (fh, fw) = size, full
    s = src[None, None].astype(np.float32)
    near = _nearest(s, full)[0]
    lin = _bilinear(s, full)[0]
    hops = _nearest(hops, full)
    # offsets to the own pixel are smooth within one source frame (bilinear), not across sources (nearest)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    rel = (xy - np.stack((xx, yy)).astype(np.float32))[None]
    rel = np.where((np.abs(lin - near) < _NEAR), _bilinear(rel, full)[0], _nearest(rel, full)[0])
    rel = rel * np.array([fw / w, fh / h], np.float32)[:, None, None]
    fy, fx = np.meshgrid(np.arange(fh), np.arange(fw), indexing="ij")
    return near[0].astype(np.int64), np.stack((fx, fy)).astype(np.float32) + rel, hops


def present(x: np.ndarray, n: int) -> np.ndarray:
    """`[n + 1]` bool: which of the values -1 .. n - 1 occur in the int array `x` (value v at v + 1)."""
    out = np.zeros(n + 1, dtype=bool)
    out[x.ravel() + 1] = True
    return out


def sourced(src: np.ndarray, xy: np.ndarray, known: Callable[[int], np.ndarray], ids: list[int]) -> np.ndarray:
    """Pixels of one frame whose source position lies on known pixels of the source frame (all four neighbours).

    `known(j)`: the known pixels of frame j; `ids`: the source frames in `src` (sorted).
    """
    out = np.zeros(src.shape, dtype=bool)
    for j in ids:
        here = src == j
        cover = sample(known(j)[None].astype(np.float32), xy[:, here], "bilinear")[0] > _F32(1) - _NEAR
        out[here] = cover
    return out


class Cache:
    """The last `_CACHED` arrays `get(j)` returned."""

    def __init__(self, get: Callable[[int], np.ndarray]) -> None:
        """`get(j)` makes frame `j`."""
        self.get, self.frames = get, dict[int, np.ndarray]()

    def __call__(self, j: int) -> np.ndarray:
        """Frame `j`, from the cache when it is there."""
        x = self.frames.pop(j, None)
        if x is None:
            x = self.get(j)
            if len(self.frames) >= _CACHED:
                del self.frames[next(iter(self.frames))]  # the least recently used
        self.frames[j] = x
        return x

    def clear(self) -> None:
        """Forget all cached frames."""
        self.frames.clear()


class Chains:
    """The flow chains of both time directions (working size) and their validity (input size).

    Direction 0 follows the chains to earlier frames, 1 to later ones. Per direction and frame: the source frame
    (-1: none), the source position, the hops, `valid`: the source position lies on known pixels, and `ids`: the
    source frames of its valid hole pixels. `left`: per frame the hole pixels neither direction sources.
    """

    def __init__(  # noqa: D107
        self,
        hole: np.ndarray,
        hole_s: np.ndarray,
        fl: tuple[np.ndarray, np.ndarray],
        tick: _Progress,
    ) -> None:
        t, h, w = hole.shape
        self.hole, self.hole_s, self.flows, self.tick = hole, hole_s, fl, tick
        self.size, self.full = (hole_s.shape[1], hole_s.shape[2]), (h, w)
        self.keys: list[int] = []  # known everywhere
        self.fields = [
            (
                np.empty((t, *self.size), np.int32),
                np.empty((t, 2, *self.size), np.float32),
                np.empty((t, *self.size), np.float32),
            )
            for _ in range(2)
        ]
        self.valid = np.zeros((2, t, h, w), dtype=bool)
        self.ids: list[list[list[int]]] = [[[] for _ in range(t)] for _ in range(2)]
        self.left = np.zeros(t, dtype=np.int64)
        self.known_cache = Cache(self.known)
        self.sweep(0, 0)
        self.sweep(1, t - 1)

    def known(self, j: int) -> np.ndarray:
        """Known pixels of frame j at the input size."""
        return np.ones_like(self.hole[j]) if j in self.keys else ~self.hole[j]

    def known_s(self, j: int) -> np.ndarray:
        """Known pixels of frame j at the working size."""
        return np.ones_like(self.hole_s[j]) if j in self.keys else ~self.hole_s[j]

    def sweep(self, d: int, start: int) -> None:
        """Follow direction d from frame `start` on (the first frame, or a keyframe: the chains end there)."""
        fwd, bwd = self.flows
        to_prev, back, order = ((bwd, fwd, 1), (fwd, bwd, -1))[d]
        t = len(self.hole)
        uses = np.zeros((t, t + 1), dtype=bool)  # the source frames (+ 1) of the hole pixels
        swept = []
        for i, src, xy, hops in sweep(self.known_s, to_prev, back, order, start=start):
            for dst, x in zip(self.fields[d], (src.astype(np.int32), xy, hops), strict=True):
                dst[i] = x
            self._valid(d, (i, src, xy, present(src, t)), uses)
            swept.append(i)
        self.known_cache.clear()
        for i in swept:
            self.ids[d][i] = uses[i, 1:].nonzero()[0].tolist()

    def _valid(self, d: int, chain: tuple[int, np.ndarray, np.ndarray, np.ndarray], uses: np.ndarray) -> None:
        """`valid[d, i]`, its source frames `uses[i]` and `left[i]` of frame i (its chains at the working size)."""
        i, src, xy, seen = chain
        fsrc, fxy, _ = upsample(src, xy, np.zeros(src.shape, np.float32), self.size, self.full)
        ok = sourced(fsrc, fxy, self.known_cache, seen[1:].nonzero()[0].tolist())
        hi = self.hole[i]
        uses[i] = present(np.where(ok & hi, fsrc, -1), len(self.hole))
        self.left[i] = (hi & ~ok & ~self.valid[1 - d, i]).sum()
        self.valid[d, i] = ok
        self.tick()

    def add_key(self, k: int) -> None:
        """Frame k is known everywhere now: the chains before it (direction 1) and after it (direction 0) change."""
        self.keys.append(k)
        self.tick.total += len(self.hole) + 1
        self.sweep(0, k)
        self.sweep(1, k)

    def left_of(self, i: int) -> np.ndarray:
        """The hole pixels of frame i that neither direction sources."""
        return self.hole[i] & ~self.valid[0, i] & ~self.valid[1, i]

    def at(self, i: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]]:
        """Frame i at the input size, per direction.

        The source frame, position, hops, validity and the source frames of the valid hole pixels.
        """
        out = []
        for d, (src, xy, hops) in enumerate(self.fields):
            up = upsample(src[i].astype(np.int64), xy[i], hops[i], self.size, self.full)
            out.append((*up, self.valid[d, i], self.ids[d][i]))
        return out


def compose(
    chains: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]],
    hi: np.ndarray,
    frame: Callable[[int], np.ndarray],
    madeup: Callable[[int], np.ndarray | None],
    i: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Frame `i` `[3, H, W]` uint8, its hole `hi` filled from both directions, and its pixels with only LaMa content.

    `chains`: per direction the source frame, position, hops, validity and source frames of the valid hole pixels of
    frame i (`Chains.at`); `frame(j)` frame j and `madeup(j)` its LaMa pixels (None: real background everywhere).
    Contributions are weighted by 1 / hops; real background, where a direction has it, wins over LaMa content of a
    keyframe.
    """
    acc = np.zeros((2, 3, hi.size), np.float32)  # real, made up
    wsum = np.zeros((2, hi.size), np.float32)
    for src, xy, hops, ok, ids in chains:
        sel = ok & hi
        for j in ids:
            here = sel & (src == j)  # the pixels that source frame j; the rest of the frame adds nothing
            at = np.flatnonzero(here)
            if not len(at):
                continue
            wt = _F32(1) / np.maximum(hops.reshape(-1)[at], _F32(1))
            pos = xy[:, here]
            colour = sample(frame(j), pos, "bilinear")
            made = madeup(j)
            fake = (
                np.zeros(len(at), bool)
                if made is None
                else sample(made[None].astype(np.float32), pos, "bilinear")[0] > 0
            )
            for n, part in enumerate((~fake, fake)):
                acc[n][:, at[part]] += colour[:, part] * wt[part]
                wsum[n][at[part]] += wt[part]
    wsum = wsum.reshape(2, *hi.shape)
    acc = acc.reshape(2, 3, *hi.shape)
    real = wsum[0] > 0
    total = np.where(real, wsum[0], wsum[1])
    filled = np.clip(np.rint(np.where(real, acc[0], acc[1]) / np.maximum(total, _EPS)), 0, 255).astype(np.uint8)
    return np.where(hi & (total > 0), filled, frame(i)), hi & ~real & (wsum[1] > 0)


def _fill(lama: RestorationModel, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """LaMa's clamped `[N, 3, H, W]` float32 image of uint8 `frames` `[N, 3, H, W]` and bool `masks` `[N, H, W]`."""
    image = _nhwc(frames.astype(np.float32) / _F32(255))
    mask = np.ascontiguousarray(masks.astype(np.float32)[..., None])
    out = np.asarray(lama(image, mask=mask, outputs="numpy").image)  # ty: ignore[unknown-argument]
    return np.clip(out.reshape(len(frames), 3, *frames.shape[-2:]), 0, 1)


def remove(
    video: np.ndarray,
    hole: np.ndarray,
    models: tuple[FlowModel, RestorationModel],
    max_size: int | None,
    tick: _Progress,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Fill `hole` `[T, H, W]` of `video` `[T, 3, H, W]` uint8: propagation, keyframe LaMa, a last LaMa pass."""
    flow, lama = models
    t, _, h, w = video.shape
    video = video.copy()  # keyframes are filled in place
    s = 1.0 if max_size is None else min(1.0, max_size / max(h, w))
    size = (max(1, round(h * s)), max(1, round(w * s)))
    hole_s = hole if size == (h, w) else pooled(hole, size)
    chains = Chains(hole, hole_s, flows(flow, video, hole_s, size, tick), tick)
    madeup: dict[int, np.ndarray] = {}  # LaMa content of the keyframes, so real background is preferred over it
    pixels, fakes = Cache(video.__getitem__), Cache(madeup.__getitem__)

    def made(j: int) -> np.ndarray | None:
        return fakes(j) if j in madeup else None

    largest = int(hole.sum((1, 2)).max())
    while True:
        count = chains.left.copy()  # per frame: hole pixels no direction sources
        k = int(np.argmax(count))
        if not largest or int(count[k]) <= max(16, _LEFT * largest) or len(chains.keys) >= _KEYFRAMES:
            break
        frame, fake = compose(chains.at(k), hole[k], pixels, made, k)
        pixels.clear()  # frame k changes
        lk = chains.left_of(k)
        filled = _fill(lama, frame[None], lk[None])
        video[k] = np.where(lk, np.rint(filled[0] * _F32(255)).astype(np.uint8), frame)
        madeup[k] = fake | lk
        chains.add_key(k)
    out, inpainted = video.copy(), np.zeros_like(hole)
    for i in range(t):
        if i in madeup:
            inpainted[i] = madeup[i]
        else:
            out[i], inpainted[i] = compose(chains.at(i), hole[i], pixels, made, i)
        tick()
    pixels.clear()
    fakes.clear()
    rest = [i for i in range(t) if int(count[i])]
    for j in range(0, len(rest), _BATCH):
        ids = rest[j : j + _BATCH]
        left = np.stack([chains.left_of(i) for i in ids])
        x = out[ids]
        filled = _fill(lama, x, left)
        out[ids] = np.where(left[:, None], np.rint(filled * _F32(255)).astype(np.uint8), x)
        inpainted[ids] |= left
    return out, inpainted, tuple(chains.keys)
