"""Transposed 3-D convolution by output phase, and the strips of big ops (torch-free: `mlx_graph` re-exports them)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

from fastforks._core.mlx import mx

if TYPE_CHECKING:
    from collections.abc import Sequence

TRANSPOSE3D_SLAB_MB = 96
EAGER_STRIPS = False  # evaluate each strip / slab as it is built (a forward that is not itself compiled or traced)


STATS_CHUNK_MB = 64  # float32 rows per partial sum of `_batch_norm_stats_lean`


@functools.partial(mx.compile, shapeless=True)
def _affine_cast(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array:
    return (x.astype(mx.float32) * scale + shift).astype(x.dtype)


def strip(y: mx.array) -> mx.array:
    """A strip or slab of a big op, evaluated at once when `EAGER_STRIPS` (its transients are freed before the next)."""
    if EAGER_STRIPS:
        mx.eval(y)
    return y


def _conv_transpose3d_phases(
    x: mx.array, w: mx.array, stride: Sequence[int], padding: Sequence[int], output_padding: Sequence[int]
) -> mx.array | None:
    """NDHWC transposed conv as one small stride-1 conv per output phase (`mx.conv_transpose3d` is ~8x slower).

    `w` is `[Cin, Cout, kd, kh, kw]`; returns None when the output is not `stride` x the input (no phase grid).
    A big output is made in depth slabs (input rows with a halo, zero beyond the ends as the full conv sees them):
    the phases, their stack and interleave of one slab are its only transients (FoundationStereo's `conv1_up` at
    104x256x376x28: 3.1 GB of transients whole, the slabs' concatenation ~0.6 GB).
    """
    dims = x.shape[1:4]
    k = w.shape[2:]
    if any(
        (n - 1) * s - 2 * p + kk + op != n * s
        for n, s, p, kk, op in zip(dims, stride, padding, k, output_padding, strict=False)
    ):
        return None
    d = dims[0]
    out_bytes = x.shape[0] * d * stride[0] * dims[1] * stride[1] * dims[2] * stride[2] * w.shape[1] * x.dtype.size
    rows = max(1, int(d * (TRANSPOSE3D_SLAB_MB << 20) // max(out_bytes, 1)))
    if rows < d:
        # Input rows a phase reads beyond its slab: the largest tap offset (1 for kernel 3, stride 2, padding 1).
        offs = [
            (r + padding[0] - j) // stride[0]
            for r in range(stride[0])
            for j in range(k[0])
            if (r + padding[0] - j) % stride[0] == 0
        ]
        halo = max(1, *(abs(o) for o in offs))
        slabs = []
        for d0 in range(0, d, rows):
            d1 = min(d, d0 + rows)
            a, b = d0 - halo, d1 + halo
            xs = x[:, max(a, 0) : min(b, d)]
            if a < 0 or b > d:
                xs = mx.pad(xs, [(0, 0), (max(-a, 0), max(b - d, 0)), (0, 0), (0, 0), (0, 0)])
            y = _conv_transpose3d_phases_whole(xs, w, stride, padding)
            slabs.append(strip(y[:, halo * stride[0] : (halo + d1 - d0) * stride[0]]))
        return mx.concatenate(slabs, axis=1)
    return _conv_transpose3d_phases_whole(x, w, stride, padding)


def _conv_transpose3d_phases_whole(x: mx.array, w: mx.array, stride: Sequence[int], padding: Sequence[int]) -> mx.array:
    """`_conv_transpose3d_phases` of the whole input in one go."""
    k = w.shape[2:]
    wt = mx.transpose(w, (1, 2, 3, 4, 0))  # [Cout, kd, kh, kw, Cin]
    taps: list[Any] = []  # per dim, per phase: (kernel indices ordered by input offset, lo pad, hi pad)
    for ax in range(3):
        s, p, kk = stride[ax], padding[ax], k[ax]
        per = []
        for r in range(s):
            ks = sorted((j for j in range(kk) if (r + p - j) % s == 0), reverse=True)  # increasing input offset
            per.append((ks, -((r + p - ks[0]) // s), (r + p - ks[-1]) // s) if ks else None)
        taps.append(per)
    out = []
    for rd in range(stride[0]):
        for rh in range(stride[1]):
            for rw in range(stride[2]):
                t = (taps[0][rd], taps[1][rh], taps[2][rw])
                if any(e is None for e in t):
                    out.append(mx.zeros((*x.shape[:4], wt.shape[0]), x.dtype))
                    continue
                sub = wt[:, t[0][0]][:, :, t[1][0]][:, :, :, t[2][0]]
                xp = x
                for ax in range(3):
                    xp = _shift_pad(xp, 1 + ax, t[ax][1], t[ax][2])
                out.append(mx.conv3d(xp, sub))
    sd, sh, sw = stride
    n, d, h, wd = x.shape[:4]
    y = mx.stack(out).reshape(sd, sh, sw, n, d, h, wd, -1)
    return mx.transpose(y, (3, 4, 0, 5, 1, 6, 2, 7)).reshape(n, d * sd, h * sh, wd * sw, -1)


def _shift_pad(x: mx.array, axis: int, lo: int, hi: int) -> mx.array:
    """Zero-pad `axis` by `lo` / `hi` (a negative amount crops instead)."""
    if lo < 0 or hi < 0:
        n = x.shape[axis]
        idx = [slice(None)] * x.ndim
        idx[axis] = slice(max(-lo, 0), n - max(-hi, 0))
        x = x[tuple(idx)]
    if lo > 0 or hi > 0:
        widths = [(0, 0)] * x.ndim
        widths[axis] = (max(lo, 0), max(hi, 0))
        x = mx.pad(x, widths)
    return x
