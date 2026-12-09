"""AnySplat's host steps around the MLX network, on MLX and NumPy: unprojection, voxel fusion, Gaussian decode.

`model.py`'s `unproject`, `voxelize` and `gaussians` with torch's CPU arithmetic and without torch. The
unprojection, the quaternion normalisation and the per-voxel sums are Metal kernels (torch's fused multiply-adds and
order of addition); the points are grouped by voxel with MLX's GPU sort; the fusion weights, scales and opacities are
NumPy (its `exp` and `log`).
"""

from __future__ import annotations

import math

import numpy as np

from fastforks._core.mlx import metal_kernel, mx
from fastforks.multiview import _splat

from .params import GS_DIM, SH, SH_DEGREE

_SOFTPLUS_LINEAR = 20  # fixed: torch's softplus threshold


# camera-space point per pixel, then torch's `einsum` on the CPU: the first product rounded, the others fused
_UNPROJECT = metal_kernel(
    name="anysplat_unproject",
    input_names=["depth", "k", "c2w"],
    output_names=["out"],
    source="""
        uint H = depth_shape[1], W = depth_shape[2];
        uint pix = thread_position_in_grid.x;
        uint s = pix / (H * W), v = (pix / W) % H, u = pix % W;
        float d = depth[pix];
        float x = metal::precise::divide((float(u) - k[s * 9 + 2]) * d, k[s * 9]);
        float y = metal::precise::divide((float(v) - k[s * 9 + 5]) * d, k[s * 9 + 4]);
        for (uint j = 0; j < 3; ++j) {
            uint row = s * 16 + j * 4;
            float acc = x * c2w[row];
            acc = metal::precise::fma(y, c2w[row + 1], acc);
            acc = metal::precise::fma(d, c2w[row + 2], acc);
            out[pix * 3 + j] = acc + c2w[row + 3];
        }
    """,
)

# one thread per voxel and column (the 3 coordinates, then the features): the voxel's points added one after the
# other in their original order, each product rounded before its sum, as torch's `index_add_` on the CPU
_FUSE = metal_kernel(
    name="anysplat_voxel_sum",
    input_names=["pts", "raw", "wt", "order", "starts"],
    output_names=["out"],
    source="""
        uint c = thread_position_in_grid.x, m = thread_position_in_grid.y;
        uint stride = raw_shape[1], columns = 3 + GS_DIM;
        float acc = 0.0f;
        for (int n = starts[m]; n < starts[m + 1]; ++n) {
            size_t i = size_t(order[n]);
            float value = c < 3 ? pts[i * 3 + c] : raw[i * stride + c - 3];
            float product = value * wt[n];
            acc = acc + product;
        }
        out[size_t(m) * columns + c] = acc;
    """,
)


# upstream's `rot / (|rot| + 1e-8)` rolled from `x y z w` to `w x y z`, with NumPy's rounding (squares added in order)
_ROTATIONS = metal_kernel(
    name="anysplat_rotations",
    input_names=["q"],
    output_names=["out"],
    source="""
        uint n = thread_position_in_grid.x;
        float4 r = float4(q[n * 4], q[n * 4 + 1], q[n * 4 + 2], q[n * 4 + 3]);
        float4 sq = r * r;
        float sum = sq.x + sq.y;
        sum = sum + sq.z;
        sum = sum + sq.w;
        float len = metal::precise::sqrt(sum) + 1e-8f;
        for (uint j = 0; j < 4; ++j) out[n * 4 + j] = metal::precise::divide(r[(j + 3) % 4], len);
    """,
)


def rotations(q: mx.array) -> mx.array:
    """The unit quaternions `[M, 4]` as `w x y z` from upstream's `x y z w`."""
    return _ROTATIONS(
        inputs=[mx.contiguous(q)],
        grid=(len(q), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[mx.float32],
    )[0]


def unproject(depth: np.ndarray, c2w: np.ndarray, k: np.ndarray) -> mx.array:
    """`model.unproject`: depth `[V, H, W]`, camera-to-world `[V, 4, 4]`, K `[V, 3, 3]` -> `[V, H, W, 3]`."""
    return _UNPROJECT(
        inputs=[mx.array(depth), mx.array(k), mx.array(c2w)],
        grid=(depth.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*depth.shape, 3)],
        output_dtypes=[mx.float32],
    )[0]


def voxels(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Voxel indices `[N, 3]` -> `(order, rank)`: the points grouped by voxel, and the voxel of each of them.

    The voxels are numbered in the sorted order of the distinct rows, as `torch.unique(dim=0)` returns them; the points
    of a voxel keep their order (`rank[n]` is the voxel of the point `order[n]`).
    """
    low = points.min(0)
    spans = [int(n) + 1 for n in points.max(0).astype(np.int64) - low]
    bits = len(points).bit_length()
    if math.prod(spans) < 2 ** (63 - bits):  # one distinct integer per point: voxel, then position; sorted on the GPU
        key = (points[:, 0].astype(np.int64) - low[0]) * spans[1] + (points[:, 1] - low[1])
        key = key * spans[2] + (points[:, 2] - low[2])
        packed = mx.sort(mx.array((key << bits) | np.arange(len(points))))
        mx.eval(packed)
        packed = np.asarray(packed)
        order = (packed & ((1 << bits) - 1)).astype(np.int32)
        step = np.diff(packed >> bits) != 0
    else:  # points far apart: stable sort on the three columns
        order = np.lexsort((points[:, 2], points[:, 1], points[:, 0])).astype(np.int32)
        step = (np.diff(points[order], axis=0) != 0).any(1)
    return order, np.concatenate(([0], np.cumsum(step, dtype=np.int32)), dtype=np.int32)


def voxelize(pts: np.ndarray, raw: mx.array, size: float) -> mx.array:
    """`model.voxelize`: one row `[x y z | features]` per voxel (softmax of the confidence), voxels in sorted order.

    `raw` is `[N, GS_DIM + 1]` (features, confidence). The weights are NumPy's; the sums run on the GPU.
    """
    order, rank = voxels(np.rint(pts / np.float32(size)).astype(np.int32))
    starts = np.concatenate(([0], np.flatnonzero(np.diff(rank)) + 1, [len(rank)]), dtype=np.int32)
    conf = raw[:, GS_DIM]
    mx.eval(conf)
    conf = np.array(conf)[order]
    e = np.exp(conf - np.maximum.reduceat(conf, starts[:-1])[rank])
    total = np.zeros(len(starts) - 1, np.float32)
    np.add.at(total, rank, e)
    wt = e / (total + np.float32(1e-6))[rank]
    columns, count = 3 + GS_DIM, len(starts) - 1
    return _FUSE(
        inputs=[mx.array(pts), raw, mx.array(wt), mx.array(order), mx.array(starts)],
        template=[("GS_DIM", GS_DIM)],
        grid=(columns, count, 1),
        threadgroup=(columns, 1, 1),
        output_shapes=[(count, columns)],
        output_dtypes=[mx.float32],
    )[0]


def _host(a: mx.array) -> np.ndarray:
    """An MLX array computed and copied into a contiguous NumPy array."""
    a = mx.contiguous(a)
    mx.eval(a)
    return np.array(a)


def gaussians(raw: mx.array, pts: mx.array, voxel_size: float) -> dict[str, np.ndarray]:
    """`model.gaussians`: per-pixel raw `[N, GS_DIM + 1]` + points `[N, 3]` -> the `gaussians/*` fields in NumPy."""
    means = _host(pts)
    if voxel_size > 0:
        fused = voxelize(means, raw, voxel_size)
        mx.eval(fused)
        means, feats = _host(fused[:, :3]), fused[:, 3:]
    else:
        feats = raw[:, :GS_DIM]
    mask = np.array(
        [1.0] + [0.1 * 0.25**deg for deg in range(1, SH_DEGREE + 1) for _ in range(2 * deg + 1)], np.float32
    )
    harmonics = _host(feats[:, 8:].reshape(-1, 3, SH) * mx.array(mask))
    rot = _host(rotations(feats[:, 4:8]))
    scales = _host(feats[:, 1:4])  # contiguous: NumPy's `exp` and `log` are several times faster on it
    softplus = np.log1p(np.exp(np.minimum(scales, np.float32(_SOFTPLUS_LINEAR))))
    softplus = np.where(scales > _SOFTPLUS_LINEAR, scales, softplus)
    return {
        "gaussians/means": means,
        "gaussians/scales": np.minimum(np.float32(0.001) * softplus, np.float32(0.3)),
        "gaussians/rotations": rot,
        "gaussians/harmonics": harmonics,
        "gaussians/opacities": _splat.sigmoid(_host(feats[:, 0])),
    }
