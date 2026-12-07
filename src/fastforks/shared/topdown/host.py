"""`fastforks.shared.topdown`'s person crop in NumPy (the array runners: no torch).

The same values as `crop_boxes`, `fixed` and `crop` there (module docstring of `shared.topdown`), computed in float32
on the host, and `dark_step` with the DARK decoding built on it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import AB_BITS, CUBIC_A, DARK_BOUND, DARK_EPS, PADDING, WARP_BITS

if TYPE_CHECKING:
    from fastforks._core.mlx import mx


def crop_boxes(boxes: np.ndarray, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """(centres `[P, 2]`, crop sizes `[P, 2]` w, h in pixels) of float32 `x0, y0, x1, y1` boxes for a net."""
    wh = (boxes[:, 2:] - boxes[:, :2]) * np.float32(PADDING)
    centre = (boxes[:, :2] + boxes[:, 2:]) * np.float32(0.5)
    aspect = np.float32(width / height)
    w, h = wh[:, 0], wh[:, 1]
    wide = w > h * aspect
    return centre, np.stack([np.where(wide, w, h * aspect), np.where(wide, w / aspect, h)], 1).astype(np.float32)


def fixed(offset: np.ndarray, step: np.ndarray, n: int) -> np.ndarray:
    """Source coordinates `offset + step * i` (i < n) as OpenCV `warpAffine` rounds a column: 1/1024, then 1/32."""
    i = np.arange(n, dtype=np.float32)
    one = np.float32(1 << AB_BITS)
    q = np.round(offset[:, None] * one) + np.round(step[:, None] * i * one)
    shift = 1 << (AB_BITS - WARP_BITS)
    return (np.floor((q + shift // 2) / shift) / (1 << WARP_BITS)).astype(np.float32)


def crop(image: np.ndarray, centre: np.ndarray, size: np.ndarray, height: int, width: int) -> np.ndarray:
    """Crops `[P, 3, height, width]` in 0..255 (integers) of `image` `[1, 3, H, W]` in [0, 1]."""
    ih, iw = image.shape[-2:]
    s = size[:, 0] / np.float32(width)
    x = fixed(centre[:, 0] - s * np.float32(width / 2), s, width)  # [P, w]
    y = fixed(centre[:, 1] - s * np.float32(height / 2), s, height)  # [P, h]
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    pixels = image[0].reshape(3, -1)
    out = np.zeros((3, centre.shape[0], height, width), dtype=np.float32)
    for dy, ty in ((0, 1 - fy), (1, fy)):
        yy = y0 + dy
        wy = (ty * ((yy >= 0) & (yy < ih)))[:, :, None]
        row = np.clip(yy, 0, ih - 1).astype(np.int64)[:, :, None] * iw
        for dx, tx in ((0, 1 - fx), (1, fx)):
            xx = x0 + dx
            wx = (tx * ((xx >= 0) & (xx < iw)))[:, None, :]
            idx = row + np.clip(xx, 0, iw - 1).astype(np.int64)[:, None, :]  # [P, h, w]
            out += np.round(pixels[:, idx].astype(np.float32) * 255) * (wy * wx)
    return np.floor(out.transpose(1, 0, 2, 3) + 0.5)


def crop_mlx(image: np.ndarray, centre: np.ndarray, size: np.ndarray, height: int, width: int) -> np.ndarray:
    """`crop` on the MLX GPU (the same float32 arithmetic in one Metal kernel): NumPy in and out."""
    from fastforks._core.mlx import mx  # noqa: PLC0415 - MLX only

    res = crop_lazy(image, centre, size, height, width, nhwc=False)
    mx.eval(res)
    return np.array(res)


def crop_lazy(  # noqa: PLR0913 - `crop`'s operands and the layout
    image: np.ndarray, centre: np.ndarray, size: np.ndarray, height: int, width: int, *, nhwc: bool = True
) -> mx.array:
    """`crop` as an unevaluated MLX array (`[P, height, width, 3]`, or `[P, 3, height, width]` without `nhwc`)."""
    from . import mlx_crop  # noqa: PLC0415 - MLX only

    s = size[:, 0] / np.float32(width)
    x = fixed(centre[:, 0] - s * np.float32(width / 2), s, width)
    y = fixed(centre[:, 1] - s * np.float32(height / 2), s, height)
    return mlx_crop.affine(image, x, y, nhwc=nhwc)


def dark_step(
    dx: np.ndarray, dy: np.ndarray, dxx: np.ndarray, dyy: np.ndarray, dxy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`dark_step` of `fastforks.shared.topdown`: DARK's Newton step, each axis bounded to `DARK_BOUND` pixels."""
    a, d = dxx + np.float32(DARK_EPS), dyy + np.float32(DARK_EPS)
    det = a * d - dxy * dxy
    ok = det != 0
    safe = np.where(ok, det, 1)
    ox = np.where(ok, (d * dx - dxy * dy) / safe, 0.0).clip(-DARK_BOUND, DARK_BOUND)
    oy = np.where(ok, (a * dy - dxy * dx) / safe, 0.0).clip(-DARK_BOUND, DARK_BOUND)
    return ox.astype(np.float32), oy.astype(np.float32)


def _reflect(i: np.ndarray, n: int) -> np.ndarray:
    """Indices `i` (outside `0..n-1` by at most `n`) under scipy's `reflect` (half-sample) border."""
    return np.where(i < 0, -i - 1, np.where(i >= n, 2 * n - 1 - i, i))


def blurred_around(hm: np.ndarray, x: np.ndarray, y: np.ndarray, sigma: float, radius: int) -> np.ndarray:
    """The 3 x 3 pixels around `(x, y)` `[P, K]` of the Gaussian-blurred heatmaps `[P, K, h, w]`: `[P, K, 3, 3]`.

    Scipy `gaussian_filter(sigma, radius=radius)` over the last two axes, `reflect` border, then edge-padded by one
    pixel (a neighbour outside the map is the border pixel). Only these nine values are computed: DARK reads no others.
    The nine share their taps, so one `2 radius + 3` square per map is read and blurred (separably) at the three
    offsets -1, 0, 1 per axis; each value is the same float32 sum in the same order.
    """
    h, w = hm.shape[-2:]
    t = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (t / np.float32(sigma)) ** 2)
    k = (k / k.sum()).astype(np.float32)
    near = np.arange(-radius - 1, radius + 2)
    # (the outermost entries of a map smaller than `radius` are read by no selected value: clipped into it)
    xs = _reflect(x[..., None] + near, w).clip(0, w - 1)  # [P, K, 2 radius + 3]
    ys = _reflect(y[..., None] + near, h).clip(0, h - 1)
    maps = np.arange(x.size).reshape(*x.shape, 1, 1) * (h * w)
    patch = np.take(hm, maps + ys[..., :, None] * w + xs[..., None, :])  # [P, K, ty, tx]
    rows = np.stack([patch[..., o] * k[0] for o in range(3)], -1)  # [P, K, ty, ox]
    for i in range(1, k.size):
        for o in range(3):
            rows[..., o] += patch[..., o + i] * k[i]
    out = rows[:, :, :3] * k[0]  # [P, K, oy, ox]
    for j in range(1, k.size):
        out += rows[:, :, j : j + 3] * k[j]
    step = np.array([-1, 0, 1])  # a neighbour outside the map: the border pixel's offset
    ox = np.clip(x[..., None] + step, 0, w - 1) - x[..., None] + 1
    oy = np.clip(y[..., None] + step, 0, h - 1) - y[..., None] + 1
    p, q = np.indices(x.shape)
    return out[p[..., None, None], q[..., None, None], oy[..., :, None], ox[..., None, :]]


def dark(hm: np.ndarray, sigma: float, radius: int, clip: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """(heatmap coordinates `[P, K, 2]` x, y after DARK, scores `[P, K]`) of float32 heatmaps `[P, K, h, w]`."""
    w = hm.shape[-1]
    flat = hm.reshape(*hm.shape[:2], -1)
    idx = flat.argmax(-1)
    score = np.take_along_axis(flat, idx[..., None], -1)[..., 0]
    xi, yi = idx % w, idx // w
    lg = np.log(blurred_around(hm, xi, yi, sigma, radius).clip(*clip))

    def at(dx: int, dy: int) -> np.ndarray:
        return lg[:, :, dy + 1, dx + 1]

    i0 = at(0, 0)
    gx, gy = 0.5 * (at(1, 0) - at(-1, 0)), 0.5 * (at(0, 1) - at(0, -1))
    dxx = at(1, 0) - 2 * i0 + at(-1, 0)
    dyy = at(0, 1) - 2 * i0 + at(0, -1)
    dxy = 0.5 * (at(1, 1) - at(1, 0) - at(0, 1) + 2 * i0 - at(-1, 0) - at(0, -1) + at(-1, -1))
    ox, oy = dark_step(gx, gy, dxx, dyy, dxy)
    return np.stack([xi.astype(np.float32) - ox, yi.astype(np.float32) - oy], -1), score


def unbiased_crop(image: np.ndarray, centre: np.ndarray, size: np.ndarray, height: int, width: int) -> np.ndarray:
    """Crops `[P, 3, height, width]` in [0, 1] of `image` `[1, 3, H, W]`: bilinear on the unbiased grid, 0 outside.

    Output pixel `(u, v)` samples `centre - size / 2 + (u, v) * size / (out - 1)` (Huang et al.'s unbiased warp).
    """
    ih, iw = image.shape[-2:]
    x = (
        centre[:, 0, None]
        - size[:, 0, None] * 0.5
        + np.arange(width, dtype=np.float32) / (width - 1) * size[:, 0, None]
    ).astype(np.float32)
    y = (
        centre[:, 1, None]
        - size[:, 1, None] * 0.5
        + np.arange(height, dtype=np.float32) / (height - 1) * size[:, 1, None]
    ).astype(np.float32)
    inside = ((x >= 0) & (x <= iw - 1))[:, None, :] & ((y >= 0) & (y <= ih - 1))[:, :, None]
    x, y = x.clip(0, iw - 1), y.clip(0, ih - 1)
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    x1, y1 = np.minimum(x0 + 1, iw - 1), np.minimum(y0 + 1, ih - 1)
    pixels = image[0].reshape(3, -1).astype(np.float32)
    out = np.zeros((3, centre.shape[0], height, width), dtype=np.float32)
    for yy, ty in ((y0, 1 - fy), (y1, fy)):
        row = yy.astype(np.int64)[:, :, None] * iw
        for xx, tx in ((x0, 1 - fx), (x1, fx)):
            idx = row + xx.astype(np.int64)[:, None, :]
            out += pixels[:, idx] * (ty[:, :, None] * tx[:, None, :])
    return out.transpose(1, 0, 2, 3) * inside[:, None]


def _cubic(t: np.ndarray) -> np.ndarray:
    """OpenCV's bicubic tap weight at distance `t` (float64)."""
    t, a = np.abs(t), CUBIC_A
    near = ((a + 2) * t - (a + 3)) * t * t + 1
    far = ((a * t - 5 * a) * t + 8 * a) * t - 4 * a
    return np.where(t <= 1, near, np.where(t < 2, far, 0.0))  # noqa: PLR2004 - kernel support


def _udp_weights(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(first tap `[P, m]` int64, float32 weights `[n, P, m]`) of source coordinates `x` for `n` taps (2: bilinear)."""
    x0 = np.floor(x)
    f = (x - x0).astype(np.float64)
    w = np.stack([1 - f, f]) if n == 2 else np.stack([_cubic(f - (k - 1)) for k in range(n)])  # noqa: PLR2004
    return x0.astype(np.int64) - (n // 2 - 1), w.astype(np.float32)


def _udp_grid(
    centre: np.ndarray, size: np.ndarray, height: int, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(source x `[P, width]`, y `[P, height]` float32, bicubic `[P]`) of the UDP warp, as `warpAffine` has them."""
    c, s = centre.astype(np.float32), size.astype(np.float32)
    m = np.array([width - 1, height - 1], np.float32) / s  # [P, 2]
    off = m * (-c + np.float32(0.5) * s)
    step = 1.0 / m.astype(np.float64)  # invertAffineTransform in float64 (no rotation), then float32
    start = (-step * off.astype(np.float64)).astype(np.float32)
    step = step.astype(np.float32)
    xs = step[:, :1] * np.arange(width, dtype=np.float32) + start[:, :1]
    ys = step[:, 1:] * np.arange(height, dtype=np.float32) + start[:, 1:]
    return xs, ys, m.min(1) >= 1


def udp_crop(image: np.ndarray, centre: np.ndarray, size: np.ndarray, height: int, width: int) -> np.ndarray:
    """Crops `[P, 3, height, width]` in 0..255 (integers) of `image` `[1, 3, H, W]` in [0, 1]: the UDP warp.

    `warpAffine` of the UDP matrix (`get_udp_warp_matrix`): bilinear where the crop is no larger than the box,
    bicubic (OpenCV's A = -0.75) where it is smaller; pixels outside the image count as 0.
    """
    ih, iw = image.shape[-2:]
    xs, ys, cubic = _udp_grid(centre, size, height, width)
    pixels = np.round(image[0] * np.float32(255)).reshape(3, -1).astype(np.float32)
    out = np.empty((centre.shape[0], 3, height, width), np.float32)
    for n in (2, 4):
        sel = np.flatnonzero(cubic if n == 4 else ~cubic)  # noqa: PLR2004 - bicubic
        if not len(sel):
            continue
        x0, wx = _udp_weights(xs[sel], n)
        y0, wy = _udp_weights(ys[sel], n)
        acc = np.zeros((3, len(sel), height, width), np.float32)
        for ky in range(n):
            yy = y0 + ky
            row = (np.clip(yy, 0, ih - 1) * iw)[:, :, None]
            wrow = (wy[ky] * ((yy >= 0) & (yy < ih)))[:, :, None]
            for kx in range(n):
                xx = x0 + kx
                w = wrow * (wx[kx] * ((xx >= 0) & (xx < iw)))[:, None, :]
                acc += pixels[:, row + np.clip(xx, 0, iw - 1)[:, None, :]] * w
        out[sel] = np.clip(np.round(acc.transpose(1, 0, 2, 3)), 0, 255)
    return out


def udp_crop_mlx(image: np.ndarray, centre: np.ndarray, size: np.ndarray, height: int, width: int) -> np.ndarray:
    """`udp_crop` with the tap gathers on the MLX GPU (NumPy: 0.45 s for three 1024 x 768 crops): NumPy in and out."""
    from fastforks._core.mlx import mx  # noqa: PLC0415 - MLX only

    ih, iw = image.shape[-2:]
    xs, ys, cubic = _udp_grid(centre, size, height, width)
    if image.dtype == np.uint8:  # the levels themselves (`Runner.uint8_input`)
        pixels = mx.array(image[0]).reshape(3, -1).astype(mx.float32)
    else:
        pixels = mx.array(np.round(image[0] * np.float32(255)).reshape(3, -1).astype(np.float32))
    out = np.empty((centre.shape[0], 3, height, width), np.float32)
    for n in (2, 4):
        sel = np.flatnonzero(cubic if n == 4 else ~cubic)  # noqa: PLR2004 - bicubic
        if not len(sel):
            continue
        x0, wx = _udp_weights(xs[sel], n)
        y0, wy = _udp_weights(ys[sel], n)
        acc = mx.zeros((3, len(sel), height, width), dtype=mx.float32)
        for ky in range(n):
            yy = y0 + ky
            row = mx.array((np.clip(yy, 0, ih - 1) * iw).astype(np.int32))[:, :, None]
            wrow = mx.array(wy[ky] * ((yy >= 0) & (yy < ih)))[:, :, None]
            for kx in range(n):
                xx = x0 + kx
                column = mx.array(np.clip(xx, 0, iw - 1).astype(np.int32))[:, None, :]
                w = wrow * mx.array(wx[kx] * ((xx >= 0) & (xx < iw)))[:, None, :]
                acc = acc + pixels[:, row + column] * w
            mx.eval(acc)  # one row of taps in flight
        res = mx.clip(mx.round(acc.transpose(1, 0, 2, 3)), 0, 255)
        mx.eval(res)
        out[sel] = np.array(res, copy=False)
    return out
