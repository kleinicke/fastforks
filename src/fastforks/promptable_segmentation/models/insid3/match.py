"""INSID3's matching and clustering in NumPy: `model.Portable.segment_reference` without torch, bit for bit.

The MLX runner's host half. Every float32 operation sums in the order of PyTorch's CPU kernels on arm64, so the maps
are those the torch code gave: the matrix products go to the same Accelerate GEMM / GEMV; `F.normalize` accumulates
with fused multiply-adds over a strided channel axis (`_unit_channels`) and in four lanes over a contiguous one
(`_unit_rows`); a contiguous mean is torch's cascade sum in four vectors (`_sum_rows`). The clustering is float64
(scikit-learn's), the same operations as `average_linkage`.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HALF = np.float32(0.5)  # fixed: upstream's threshold of resized binary masks
EPS = np.float32(1e-12)  # fixed: `F.normalize`'s floor
LANES = 4  # fixed: float32 lanes of a NEON vector (torch's CPU reductions)
LEVELS = 4  # fixed: torch's cascade summation
BLOCK = 64  # fixed: rows of the distance matrix handled together in a merge round (a speed choice: stays in cache)
THREADS = 4  # fixed: threads that share those blocks (NumPy releases the GIL; torch ran the rounds multi-threaded)


def merge_plan(
    nn_d: np.ndarray, nn: np.ndarray, size: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """The merges of a round: mutual nearest-neighbour rows `i < j` closer than `threshold`, and their row weights."""
    r = np.arange(nn.shape[0])
    i = np.flatnonzero((nn[nn] == r) & (r < nn) & (nn_d < threshold))
    if i.size == 0:
        return None
    j = nn[i]
    a = size[i] / (size[i] + size[j])
    return i, j, a, 1.0 - a


State = tuple[np.ndarray, np.ndarray, np.ndarray]  # ids, size, owner


def merged(state: State, i: np.ndarray, j: np.ndarray, keep: np.ndarray) -> State:
    """The bookkeeping after merging rows `j` into rows `i`: `ids` and `size` of the rows kept, `owner` relabelled."""
    ids, size, owner = state
    size = size.copy()
    size[i] += size[j]
    remap = np.arange(owner.shape[0])
    remap[ids[j]] = ids[i]
    return ids[keep], size[keep], remap[owner]


def merge_rounds(d: np.ndarray, ids: np.ndarray, size: np.ndarray, owner: np.ndarray, threshold: float) -> np.ndarray:
    """`model.average_linkage`'s merge rounds in numpy, from a state of its loop; returns `owner`.

    The same float64 operations, so the same merges (argmin returns the first minimum, as torch's `min`).
    """
    threads = min(THREADS, os.cpu_count() or 1) if d.shape[0] > BLOCK * THREADS else 1
    with ThreadPoolExecutor(threads) as pool:  # starts no thread unless used; per call: nothing survives a fork
        while d.shape[0] > 1:
            m = d.shape[0]
            nn = d.argmin(1)
            found = merge_plan(d[np.arange(m), nn], nn, size, threshold)
            if found is None:
                break
            i, j, a, b = found
            keep = np.ones(m, dtype=bool)
            keep[j] = False
            d = _merge_distances(d, i, j, (a, b), np.flatnonzero(keep), pool if threads > 1 else None)
            ids, size, owner = merged((ids, size, owner), i, j, keep)
    return owner


def _merge_distances(  # noqa: PLR0913, PLR0917 - one round's indices and weights
    d: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    weights: tuple[np.ndarray, np.ndarray],
    rows: np.ndarray,
    pool: ThreadPoolExecutor | None,
) -> np.ndarray:
    """Lance-Williams: the rows of the merged clusters `i` (in place), then their columns; returns `d[rows][:, rows]`.

    The columns are updated and the kept rows and columns gathered a block of rows at a time: writing `d[:, i]` of the
    whole matrix walks it down its columns (a 4096-patch grid: the rounds 0.47 -> 0.2 s on an M1 Pro).
    """
    a, b = weights
    d[i] = a[:, None] * d.take(i, axis=0) + b[:, None] * d.take(j, axis=0)
    out = np.empty((rows.size, rows.size))

    def gather(start: int) -> None:
        block = d.take(rows[start : start + BLOCK], axis=0)
        left, right = block.take(i, axis=1), block.take(j, axis=1)
        left *= a
        right *= b
        left += right
        block[:, i] = left
        block.take(rows, axis=1, out=out[start : start + BLOCK], mode="clip")  # "raise" would buffer `out`

    starts = range(0, rows.size, BLOCK)
    list((map if pool is None or len(starts) <= THREADS else pool.map)(gather, starts))
    return out


def average_linkage(x: np.ndarray, threshold: float) -> np.ndarray:
    """`model.average_linkage` of unit rows `x` `[N, C]` float32: `[N]` int64 labels, numbered by first point."""
    cos = x @ x.T
    np.maximum(cos, np.float32(-1), out=cos)
    np.minimum(cos, np.float32(1), out=cos)
    np.subtract(np.float32(1), cos, out=cos)
    d = cos.astype(np.float64)
    del cos
    np.fill_diagonal(d, math.inf)
    n = x.shape[0]
    owner = merge_rounds(d, np.arange(n), np.ones(n), np.arange(n), threshold)
    return np.unique(owner, return_inverse=True)[1].astype(np.int64)


def _cascade(blocks: np.ndarray) -> np.ndarray:
    """Torch's `multi_row_sum`: the cascade sum over the first axis of float32 `blocks` `[n, ...]`."""
    n = blocks.shape[0]
    power = max(4, (n - 1).bit_length() // LEVELS) if n > 1 else 4
    step = 1 << power
    acc = np.zeros((LEVELS, *blocks.shape[1:]), np.float32)
    i = 0
    while i + step <= n:
        for _ in range(step):
            acc[0] += blocks[i]
            i += 1
        for j in range(1, LEVELS):
            acc[j] += acc[j - 1]
            acc[j - 1] = 0
            if i & ((step - 1) << (j * power)):
                break
    for k in range(i, n):
        acc[0] += blocks[k]
    for j in range(1, LEVELS):
        acc[0] += acc[j]
    return acc[0]


def _sum_rows(x: np.ndarray) -> np.ndarray:
    """`x.sum(-1)` of contiguous float32 `[R, K]` as torch's CPU kernel (`vec_sum`: four vectors of four lanes).

    The `K % 4` last values are summed first, then the lanes are added to them.
    """
    r, k = x.shape
    vectors = k // LANES
    groups = vectors // LANES
    block = x[:, : groups * LANES * LANES].reshape(r, groups, LANES, LANES).transpose(1, 0, 2, 3)
    acc = _cascade(block)  # [R, 4 vectors, 4 lanes]
    for v in range(groups * LANES, vectors):
        acc[:, 0] += x[:, v * LANES : (v + 1) * LANES]
    for v in range(1, LANES):
        acc[:, 0] += acc[:, v]
    total = np.zeros(r, np.float32)
    for i in range(vectors * LANES, k):
        total += x[:, i]
    for lane in range(LANES):
        total += acc[:, 0, lane]
    return total


def _sum_columns(x: np.ndarray) -> np.ndarray:
    """`x.sum(0)` of float32 `[M, 2]` as torch's CPU kernel (a strided reduction: four interleaved cascades)."""
    whole = x.shape[0] // LANES * LANES
    acc = _cascade(x[:whole].reshape(-1, LANES, x.shape[1]))  # [4, 2]
    for row in x[whole:]:
        acc[0] += row
    for k in range(1, LANES):
        acc[0] += acc[k]
    return acc[0]


def _unit_rows(x: np.ndarray) -> np.ndarray:
    """`F.normalize(x, dim=-1)` of contiguous float32 `[R, C]`, `C` a multiple of four (torch's four-lane norm)."""
    squares = (x * x).reshape(x.shape[0], -1, LANES)
    lanes = np.add.reduce(squares, axis=1)  # a strided axis: NumPy adds in order  # ty: ignore[no-matching-overload]
    total = lanes[:, 0].copy()
    for lane in range(1, LANES):
        total += lanes[:, lane]
    return x / np.maximum(np.sqrt(total), EPS)[:, None]


def _unit_channels(x: np.ndarray) -> np.ndarray:
    """`F.normalize(x, dim=1)` of float32 `[B, C, h, w]`: torch adds the squares channel by channel, fused."""
    total = np.zeros((x.shape[0], 1, *x.shape[2:]), np.float32)
    for c in range(x.shape[1]):
        v = x[:, c : c + 1].astype(np.float64)  # the float64 square of a float32 is exact
        total = (v * v + total).astype(np.float32)
    return x / np.maximum(np.sqrt(total), EPS)


def _nearest(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`F.interpolate(mask, size, mode="nearest")` of `[H, W]`."""
    rows, cols = (
        np.minimum(np.floor(np.arange(o, dtype=np.float32) * (np.float32(i) / np.float32(o))).astype(np.int64), i - 1)
        for i, o in zip(mask.shape, size, strict=True)
    )
    return mask[rows[:, None], cols[None]]


def _bilinear(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear (`align_corners=False`) resize of a float32 `[H, W]` binary mask by a whole factor (weights 1/2)."""
    from fastforks.shared.mlx_resize import linear_taps  # noqa: PLC0415  (imports MLX: the Apple path only)

    (i, wi), (j, wj) = (linear_taps(n, o) for n, o in zip(mask.shape, size, strict=True))
    top, bottom = (mask[r][:, j[0]] * wj[0] + mask[r][:, j[1]] * wj[1] for r in i)
    return top * wi[0][:, None] + bottom * wi[1][:, None]


def _downsample_mask(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    """Upstream `downsample_mask`: `[H, W]` bool -> `[h, w]` bool, never empty for a non-empty mask."""
    values = mask.astype(np.float32)
    down = _bilinear(values, (h, w)) > HALF
    if not down.any():
        down = _nearest(values, (h, w)) > HALF
        if not down.any() and mask.any():
            at = np.ascontiguousarray(np.argwhere(mask).astype(np.float32))  # [M, 2]
            centre = _sum_columns(at) / np.float32(at.shape[0]) / np.float32(mask.shape[-1] // w)
            down[int(centre[0]), int(centre[1])] = True
    return down


def _quantile(x: np.ndarray, q: float) -> np.float32:
    """`torch.quantile(x, q)` of float32 `[N]` (linear interpolation: float32 `q`, a fused float32 lerp)."""
    s = np.sort(x)
    rank = float(np.float32(q)) * (s.size - 1)
    below = int(rank)
    weight = np.float32(rank - below)
    a, b = s[below], s[math.ceil(rank)]
    if weight < HALF:
        return np.float32(np.float64(weight) * np.float64(b - a) + np.float64(a))
    return np.float32(-np.float64(b - a) * np.float64(np.float32(1) - weight) + np.float64(b))


def _nearest_rows(sim: np.ndarray) -> np.ndarray:
    """`sim.argmax(0)` (the first on ties) row by row: NumPy's own transposes a `[4096, 4096]` matrix (4x slower)."""
    best, index = sim[0].copy(), np.zeros(sim.shape[1], np.intp)
    for i in range(1, sim.shape[0]):
        row = sim[i]
        greater = row > best
        np.copyto(best, row, where=greater)
        np.copyto(index, i, where=greater)
    return index


def _cluster_means(x: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """Per-cluster means `[K, C]` of rows `x` `[N, C]` (rows added in order, as `index_add_`)."""
    total = np.zeros((k, x.shape[1]), np.float32)
    x = np.ascontiguousarray(x)
    for row, label in zip(x, labels.tolist(), strict=True):
        total[label] += row
    return total / np.maximum(np.bincount(labels, minlength=k), 1).astype(np.float32)[:, None]


def segment_reference(  # noqa: PLR0913, PLR0917 - upstream's steps
    p_perp: np.ndarray,
    target: np.ndarray,
    references: np.ndarray,
    masks: list[np.ndarray],
    size: tuple[int, int],
    tau: float,
    merge_threshold: float,
) -> dict[str, np.ndarray]:
    """`model.Portable.segment_reference`: target mask `[h, w]` bool and similarity to the reference prototype.

    Args:
        p_perp: Positional projector `[C, C]` float32.
        target: Unit features of the target `[1, C, h, w]` float32.
        references: Unit features of the references `[S, C, h, w]` float32.
        masks: Per reference `[H_s, W_s]` bool (resized to `size` with nearest as upstream).
        size: The square network input.
        tau: Clustering similarity threshold.
        merge_threshold: Cluster aggregation threshold.
    """
    _, c, h, w = target.shape
    s = references.shape[0]
    f = np.concatenate([references, target])
    deb = _unit_channels((p_perp @ f.reshape(s + 1, c, h * w)).reshape(s + 1, c, h, w))
    ref_deb, tgt_deb, tgt = deb[:s], deb[s], target[0]
    sq = [_nearest(m.astype(np.float32), size) > HALF for m in masks]
    small = [_downsample_mask(m, h, w) for m in sq]
    protos = []
    for i in range(s):
        if small[i].any():
            chosen = np.ascontiguousarray(ref_deb[i][:, small[i]])  # [C, K]
            protos.append(_sum_rows(chosen) / np.float32(chosen.shape[1]))
    tgt_deb_flat = tgt_deb.reshape(c, -1)  # [C, N]
    if not protos:  # every reference mask is empty
        return {"masks": np.zeros((h, w), bool), "similarity": np.zeros((h, w), np.float32)}
    proto = _unit_rows(_cascade(np.stack(protos))[None] / np.float32(len(protos)))[0]  # [C]
    fg_sim = proto @ tgt_deb_flat  # [N]
    out = {"similarity": fg_sim.reshape(h, w)}
    forward = fg_sim > 0
    if not forward.any():
        forward = fg_sim > _quantile(fg_sim, 0.9)
    votes = np.zeros(h * w, np.int32)
    for i in range(s):  # backward: the target patch's nearest reference patch lies in the mask
        best = _nearest_rows(ref_deb[i].reshape(c, -1).T @ tgt_deb_flat)
        votes += small[i].reshape(-1)[best]
    candidate = forward & (votes >= math.ceil(s / 2))
    if not candidate.any():
        return out | {"masks": candidate.reshape(h, w)}
    tgt_flat = tgt.reshape(c, -1).T  # [N, C]
    labels = average_linkage(tgt_flat, 1.0 - tau)
    k = int(labels.max()) + 1
    protos_deb = _unit_rows(_cluster_means(tgt_deb_flat.T, labels, k))
    protos_orig = _unit_rows(_cluster_means(tgt_flat, labels, k))
    counts = np.bincount(labels, minlength=k).astype(np.float32)
    matched = np.bincount(labels[candidate], minlength=k).astype(np.float32)
    area = matched / counts
    cross_matched = np.where(matched == 0, np.float32(-math.inf), protos_deb @ proto)
    seed = int(np.argmax(cross_matched))  # the matched cluster closest to the reference (first on ties)
    intra = protos_orig @ protos_orig[seed]
    cross = _cluster_means(fg_sim[:, None], labels, k)[:, 0]
    area[seed] = 1.0
    score = cross * intra * area
    return out | {"masks": (score[labels] > np.float32(merge_threshold)).reshape(h, w)}
