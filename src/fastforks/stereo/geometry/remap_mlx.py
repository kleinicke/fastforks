"""The bilinear resample of `Rectification.remap` and `warp_homography` on MLX: `grid_sample` on the CPU, bit for bit.

Images are read and written channel-last as NumPy holds them, uint8 / uint16 / float32 without a float copy on either
side. Bilinear, zero padding, either `align_corners`; floating-point contraction is off, so each product and sum is
rounded on its own as on the CPU, and a pixel outside the image is not read (its NaN must not enter the sum). A 1080p
pair takes about 12 ms (NumPy on 6 threads: 70 ms). Only non-finite grid coordinates (a point exactly on a
homography's line at infinity) may give 0 here and NaN on the CPU.
"""

from __future__ import annotations

import numpy as np

from fastforks._core.mlx import metal_kernel, mx, runtime_sizes

__all__ = ["resample"]

# One thread per output pixel `(x, y, image)`; the images are split evenly over the grids, in order.
_RESAMPLE = metal_kernel(
    name="stereo_remap",
    input_names=["src", "grid", "dims", "limits"],
    output_names=["out"],
    source="""
    #pragma METAL fp contract(off)
    const int H = dims[0], W = dims[1], C = dims[2], per_grid = dims[3];
    const int n = thread_position_in_grid.z, yo = thread_position_in_grid.y, xo = thread_position_in_grid.x;
    const int h = grid_shape[1], w = grid_shape[2];
    const size_t at = (size_t(n) * h + yo) * w + xo;
    const size_t g = 2 * ((size_t(n / per_grid) * h + yo) * w + xo);  // no pointers: MLX binds tiny arrays `constant`
    const float gx = grid[g] + 1.0f, gy = grid[g + 1] + 1.0f;
    const float ix = ALIGN ? gx * (float(W - 1) / 2.0f) : gx * (float(W) / 2.0f) - 0.5f;
    const float iy = ALIGN ? gy * (float(H - 1) / 2.0f) : gy * (float(H) / 2.0f) - 0.5f;
    const float fx = metal::floor(ix), fy = metal::floor(iy);
    const float dx = ix - fx, dy = iy - fy, ex = 1.0f - dx, ey = 1.0f - dy;
    const int x0 = int(fx), y0 = int(fy);
    const bool l = x0 >= 0 && x0 < W, r = x0 + 1 >= 0 && x0 + 1 < W;
    const bool t = y0 >= 0 && y0 < H, b = y0 + 1 >= 0 && y0 + 1 < H;
    const float w00 = (l && t) ? ey * ex : 0.0f, w01 = (r && t) ? ey * dx : 0.0f;
    const float w10 = (l && b) ? dy * ex : 0.0f, w11 = (r && b) ? dy * dx : 0.0f;
    const int a = metal::clamp(x0, 0, W - 1), a1 = metal::clamp(x0 + 1, 0, W - 1);
    const int c0 = metal::clamp(y0, 0, H - 1), c1 = metal::clamp(y0 + 1, 0, H - 1);
    const size_t image = size_t(n) * H * W * C;
    for (int c = 0; c < C; ++c) {
        float v = (l && t) ? float(src[image + (size_t(c0) * W + a) * C + c]) * w00 : 0.0f;
        v += (r && t) ? float(src[image + (size_t(c0) * W + a1) * C + c]) * w01 : 0.0f;
        v += (l && b) ? float(src[image + (size_t(c1) * W + a) * C + c]) * w10 : 0.0f;
        v += (r && b) ? float(src[image + (size_t(c1) * W + a1) * C + c]) * w11 : 0.0f;
        v = v < limits[0] ? limits[0] : v;  // NaN passes
        v = v > limits[1] ? limits[1] : v;
        if (INTEGER) {
            v = metal::rint(v);
        }
        out[at * C + c] = static_cast<U>(v);
    }
""",
)


def resample(
    src: np.ndarray, grid: np.ndarray, limits: tuple[float, float], *, align_corners: bool = True
) -> np.ndarray:
    """`src [N, H, W, C]` (uint8, uint16 or float32) sampled at `grid [G, h, w, 2]`, clamped to `limits`.

    The images are split evenly over the `G` grids, in order (`N` a multiple of `G`); integer outputs are rounded half
    to even.
    """
    n, height, width, channels = src.shape
    grids, h, w, _ = grid.shape
    x = mx.array(np.ascontiguousarray(src))
    out = _RESAMPLE(
        inputs=[x, mx.array(grid), runtime_sizes(height, width, channels, n // grids), mx.array(limits, mx.float32)],
        template=[("T", x.dtype), ("U", x.dtype), ("INTEGER", src.dtype.kind == "u"), ("ALIGN", align_corners)],
        grid=(w, h, n),
        threadgroup=(32, 8, 1),
        output_shapes=[(n, h, w, channels)],
        output_dtypes=[x.dtype],
    )[0]
    mx.eval(out)
    return np.array(out)
