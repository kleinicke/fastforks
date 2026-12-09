"""A few of PyTorch's CPU kernels in NumPy, bit for bit, so image code that blurs, pools and blends needs no torch.

`area_resize` is `F.interpolate(mode="area")`, `bilinear_resize` is `mode="bilinear", align_corners=False`
(`linear_matrix`: its weights as a dense matrix, for matrix-product resizes), `nearest_resize` is `mode="nearest"` and
`dilate` is a stride-1 `F.max_pool2d` (all float32). The sums are added in
the order of torch 2.x's CPU kernels (the adaptive average pool's window sums, the reduction behind a mean over
`(H, W)`), the bilinear weights as its compiled kernels evaluate them (fused multiply-adds), so the results equal the
torch ones to the last bit; `tests/test_torch_cpu_np.py` compares them on random shapes. A different torch build
(another SIMD width or contraction) could change the last bit of the bilinear and mean kernels.
"""

from __future__ import annotations

import functools

import numpy as np

__all__ = ["area_resize", "bilinear_resize", "dilate", "fma32", "linear_matrix", "linear_taps", "nearest_resize"]

_F = np.float32
_SMALL = 128  # torch's bilinear: outputs with OH + OW <= 128 run its channels-last kernel (fused four-corner form)
_LANES = 4  # the vector width of torch's reduction kernels (float32 lanes of a 128-bit register)


def fma32(a: np.ndarray | np.float32, b: np.ndarray | np.float32, c: np.ndarray | np.float32) -> np.ndarray:
    """`a * b + c` of float32 values rounded once (the product is exact in float64; the sum is rounded to odd first)."""
    p = np.asarray(a, np.float64) * np.asarray(b, np.float64)
    c64 = np.asarray(c, np.float64)
    s = p + c64
    bb = s - p
    err = (p - (s - bb)) + (c64 - bb)  # the exact rounding error of `s` (TwoSum)
    s = np.ascontiguousarray(s)
    bits = s.view(np.int64)
    odd = (err != 0) & ((bits & 1) == 0)  # round to odd: a float64 midpoint of two float32 would round twice
    step = np.where((err > 0) == (s > 0), 1, -1)
    return np.where(odd, bits + step, bits).view(np.float64).astype(_F)


def linear_taps(n_in: int, n_out: int, *, align_corners: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear taps of one axis: source indices `[2, n_out]` and their float32 weights (torch's, bit for bit)."""
    if align_corners:
        real = (_F(n_in - 1) / _F(n_out - 1) if n_out > 1 else _F(0)) * np.arange(n_out, dtype=_F)
    else:
        s = np.float64(_F(n_in) / _F(n_out))
        real = np.maximum((s * (np.arange(n_out, dtype=_F) + _F(0.5)) - 0.5).astype(_F), _F(0))  # fma: product exact
    i0 = np.minimum(np.floor(real).astype(np.int64), n_in - 1)
    l1 = (real - i0).astype(_F)
    return np.stack([i0, np.minimum(i0 + 1, n_in - 1)]), np.stack([_F(1) - l1, l1])


@functools.lru_cache(maxsize=64)
def linear_matrix(n_in: int, n_out: int, *, align_corners: bool = False) -> np.ndarray:
    """`[n_out, n_in]` float32 matrix of torch's bilinear `F.interpolate` along one axis (read-only, cached).

    Its entries are torch's weights bit for bit (both taps of a clamped edge sample added); a product with it rounds
    like any matrix product, not like torch's kernel (`bilinear_resize` does that).
    """
    (i0, i1), (w0, w1) = linear_taps(n_in, n_out, align_corners=align_corners)
    m = np.zeros((n_out, n_in), _F)
    rows = np.arange(n_out)
    np.add.at(m, (rows, i0), w0)
    np.add.at(m, (rows, i1), w1)
    m.flags.writeable = False
    return m


def _window_taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """The first and one past the last source index of each output cell of an adaptive average pool."""
    o = np.arange(n_out)
    return (o * n_in) // n_out, -((-(o + 1) * n_in) // n_out)


def _area_mean(plane: np.ndarray) -> np.float32:
    """The float32 mean of a 2-D plane as `torch.mean` over `(H, W)`: one reduction when the rows are contiguous."""
    h, w = plane.shape
    if plane.strides[0] == w * plane.itemsize or h == 1:  # the rows coalesce into one run
        run = np.ascontiguousarray(plane.reshape(-1))
        return _F(_F(_F(0) + _run_sum(run)) / _F(h * w))
    if w == 1:  # a strided column: the scalar row sum
        return _F(_F(_F(0) + _scalar_sum(lambda i: _F(plane[i, 0]), h, ())) / _F(h))
    total = _F(0)
    for row in plane:
        total = _F(total + _run_sum(np.ascontiguousarray(row)))
    return _F(total / _F(h * w))


def _ceil_log2(n: int) -> int:
    return 0 if n <= 1 else int(n - 1).bit_length()


def _cascade(load: object, size: int, nrows: int, shape: tuple[int, ...]) -> list[np.ndarray]:  # noqa: C901 - one loop nest
    """Torch's `multi_row_sum` (cascade of 4 levels): `load(i, k)` is element `i` of accumulator `k`."""
    levels = 4
    log_step = max(4, _ceil_log2(size) // levels)
    step, mask = 1 << log_step, (1 << log_step) - 1
    acc = [[np.zeros(shape, _F) for _ in range(nrows)] for _ in range(levels)]
    i = 0
    while i + step <= size:
        for _ in range(step):
            for k in range(nrows):
                acc[0][k] = acc[0][k] + load(i, k)  # ty: ignore[call-non-callable]
            i += 1
        for j in range(1, levels):
            for k in range(nrows):
                acc[j][k] = acc[j][k] + acc[j - 1][k]
                acc[j - 1][k] = np.zeros(shape, _F)
            if (i & (mask << (j * log_step))) != 0:
                break
    while i < size:
        for k in range(nrows):
            acc[0][k] = acc[0][k] + load(i, k)  # ty: ignore[call-non-callable]
        i += 1
    for j in range(1, levels):
        for k in range(nrows):
            acc[0][k] = acc[0][k] + acc[j][k]
    return acc[0]


def _scalar_sum(load: object, size: int, shape: tuple[int, ...]) -> np.ndarray:
    """Torch's `row_sum` with 4 independent accumulators (instruction-level parallelism)."""
    ilp = 4
    size_ilp = size // ilp
    parts = _cascade(lambda i, k: load(i * ilp + k), size_ilp, ilp, shape)  # ty: ignore[call-non-callable]
    for i in range(size_ilp * ilp, size):
        parts[0] = parts[0] + load(i)  # ty: ignore[call-non-callable]
    for k in range(1, ilp):
        parts[0] = parts[0] + parts[k]
    return parts[0]


def _run_sum(run: np.ndarray) -> np.float32:
    """The float32 sum of a contiguous 1-D run as torch's vectorised reduction (4 lanes, then the lanes in order)."""
    n = len(run)
    if n >= _LANES:
        nv = n // _LANES
        lanes = _scalar_sum(lambda i: run[i * _LANES : (i + 1) * _LANES].copy(), nv, (_LANES,))
        total = _F(0)
        for k in range(nv * _LANES, n):
            total = _F(total + run[k])
        for k in range(_LANES):
            total = _F(total + lanes[k])
        return total
    return _F(_scalar_sum(lambda i: _F(run[i]), n, ()))


def area_resize(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`F.interpolate(x, size, mode="area")` of a float32 `[..., H, W]` array (any strides, as a torch view).

    Each output cell is the float32 sum of its window (row-major, one by one) divided by the window height and then by
    its width, as torch's adaptive average pool; a `(1, 1)` output is a mean over `(H, W)`, which torch reduces in
    another order (`_area_mean`).
    """
    oh, ow = int(size[0]), int(size[1])
    *lead, h, w = x.shape
    flat = x.reshape(-1, h, w)
    if oh == 1 and ow == 1:
        means = np.array([_area_mean(p) for p in flat], _F)
        return means.reshape(*lead, 1, 1)
    y0, y1 = _window_taps(h, oh)
    x0, x1 = _window_taps(w, ow)
    acc = np.zeros((flat.shape[0], oh, ow), _F)
    for dy in range(int((y1 - y0).max())):
        rows = flat[:, np.minimum(y0 + dy, h - 1)]
        in_y = (y0 + dy) < y1
        for dx in range(int((x1 - x0).max())):
            take = in_y[:, None] & ((x0 + dx) < x1)[None]
            acc = np.where(take, acc + rows[:, :, np.minimum(x0 + dx, w - 1)], acc)
    out = acc / (y1 - y0).astype(_F)[:, None] / (x1 - x0).astype(_F)[None]
    return out.reshape(*lead, oh, ow)


def bilinear_resize(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`F.interpolate(x[None], size, mode="bilinear", align_corners=False)[0]` of a float32 `[C, h, w]` array.

    Outputs with `H + W <= 128` take torch's four-corner kernel (the weights `wy * wx`, one fused multiply-add per
    corner, in whole 4-channel lanes summed apart); larger ones its separable kernel (x then y, fused).
    """
    c, oh, ow = x.shape[0], int(size[0]), int(size[1])
    (iy, wy), (ix, wx) = linear_taps(x.shape[1], oh), linear_taps(x.shape[2], ow)
    r0, r1 = x[:, iy[0]], x[:, iy[1]]
    x00, x01, x10, x11 = r0[:, :, ix[0]], r0[:, :, ix[1]], r1[:, :, ix[0]], r1[:, :, ix[1]]
    a0, a1, b0, b1 = wx[0][None, None], wx[1][None, None], wy[0][None, :, None], wy[1][None, :, None]
    if oh + ow > _SMALL:
        t0 = fma32(x00, a0, x01 * a1)
        t1 = fma32(x10, a0, x11 * a1)
        return fma32(t0, b0, t1 * b1)
    w00, w01, w10, w11 = b0 * a0, b0 * a1, b1 * a0, b1 * a1
    p01 = x01 * w01
    v = fma32(x10, w10, fma32(x00, w00, p01))
    out = fma32(x11, w11, v)
    lanes = c - c % _LANES  # the leading whole 4-channel lanes are summed as vectors
    if lanes:
        p00, p10, p11 = x00 * w00, x10 * w10, x11 * w11
        out[:lanes] = p00[:lanes] + (p01[:lanes] + (p10[:lanes] + p11[:lanes]))
    return out


def nearest_resize(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`F.interpolate(x, size, mode="nearest")` of a `[..., h, w]` array: source `floor(dst * (in / out))` (float32)."""
    oh, ow = int(size[0]), int(size[1])
    h, w = x.shape[-2:]
    iy = np.minimum(np.floor(np.arange(oh, dtype=_F) * (_F(h) / _F(oh))).astype(np.int64), h - 1)
    ix = np.minimum(np.floor(np.arange(ow, dtype=_F) * (_F(w) / _F(ow))).astype(np.int64), w - 1)
    return x[..., iy[:, None], ix[None]]


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """`F.max_pool2d(mask[None, None], 2 * radius + 1, stride=1, padding=radius)[0, 0]` of a float32 `[H, W]` array."""
    h, w = mask.shape
    padded = np.pad(mask, radius, constant_values=-np.inf)
    rows = padded[0:h]
    for k in range(1, 2 * radius + 1):
        rows = np.maximum(rows, padded[k : k + h])
    out = rows[:, 0:w]
    for k in range(1, 2 * radius + 1):
        out = np.maximum(out, rows[:, k : k + w])
    return out
