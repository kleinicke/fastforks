"""The top-down person crops as one Metal kernel each on Apple MLX (`shared.topdown.host` states the maths).

One thread per output pixel: its four taps and the three channels, instead of a gather per tap over the whole batch
(RTMPose, 15 people at 256 x 256, M1 Pro: 8.4 ms -> 1.5 ms). Image and coordinate sizes are read from buffers, so one
pipeline serves every image, crop and batch size. The image is float32 in `[0, 1]` or the uint8 levels
(`Runner.uint8_input`: a quarter of the upload and no full-size float32 host copy), with the same output bits.
"""

from __future__ import annotations

import numpy as np

from fastforks._core.mlx import metal_kernel, mx

__all__ = ["affine", "unbiased"]

# `dims`: image height, image width, crop width, crop height, 1 for NHWC output (else NCHW), 1 for uint8 `pix`
_HEAD = """
    #pragma METAL fp contract(off)  // the same ulps as separate array operations
    uint u = thread_position_in_grid.x, v = thread_position_in_grid.y, p = thread_position_in_grid.z;
    int H = int(dims[0]), W = int(dims[1]);
    uint w = dims[2], h = dims[3];
    size_t plane = size_t(H) * W;
    size_t o = dims[4] ? ((size_t(p) * h + v) * w + u) * 3 : (size_t(p) * 3 * h + v) * w + u;
    size_t step = dims[4] ? 1 : size_t(h) * w;
"""

_AFFINE = metal_kernel(
    name="topdown_affine_crop",
    input_names=["pix", "x", "y", "dims"],
    output_names=["out"],
    source=_HEAD
    + """
    float gain = dims[5] ? 1.0f : 255.0f;  // to 0..255 levels
    float xs = x[p * w + u], ys = y[p * h + v];
    float x0 = floor(xs), y0 = floor(ys);
    float fx = xs - x0, fy = ys - y0;
    float3 acc = float3(0.0f);
    for (int dy = 0; dy < 2; ++dy) {
        float cy = y0 + float(dy);
        float wy = (dy ? fy : 1.0f - fy) * float(cy >= 0.0f && cy < float(H));
        size_t row = size_t(clamp(cy, 0.0f, float(H - 1))) * W;
        for (int dx = 0; dx < 2; ++dx) {
            float cx = x0 + float(dx);
            float wx = (dx ? fx : 1.0f - fx) * float(cx >= 0.0f && cx < float(W));
            size_t i = row + size_t(clamp(cx, 0.0f, float(W - 1)));
            float3 tap = float3(pix[i], pix[plane + i], pix[2 * plane + i]);
            acc += rint(tap * gain) * (wy * wx);
        }
    }
    float3 res = floor(acc + 0.5f);
    for (int c = 0; c < 3; ++c) out[o + c * step] = res[c];
""",
)

_UNBIASED = metal_kernel(
    name="topdown_unbiased_crop",
    input_names=["pix", "x", "y", "inx", "iny", "unit", "dims"],
    output_names=["out"],
    source=_HEAD
    + """
    float xs = x[p * w + u], ys = y[p * h + v];
    float x0 = floor(xs), y0 = floor(ys);
    float fx = xs - x0, fy = ys - y0;
    float x1 = min(x0 + 1.0f, float(W - 1)), y1 = min(y0 + 1.0f, float(H - 1));
    size_t r0 = size_t(y0) * W, r1 = size_t(y1) * W;
    size_t i00 = r0 + size_t(x0), i01 = r0 + size_t(x1), i10 = r1 + size_t(x0), i11 = r1 + size_t(x1);
    float w00 = (1.0f - fy) * (1.0f - fx), w01 = (1.0f - fy) * fx, w10 = fy * (1.0f - fx), w11 = fy * fx;
    float keep = float(inx[p * w + u] && iny[p * h + v]);
    for (int c = 0; c < 3; ++c) {
        size_t b = c * plane;
        // uint8 levels through the host's float32 `level / 255` table (a Metal division may round differently)
        float4 t = float4(pix[b + i00], pix[b + i01], pix[b + i10], pix[b + i11]);
        if (dims[5]) t = float4(unit[uint(t.x)], unit[uint(t.y)], unit[uint(t.z)], unit[uint(t.w)]);
        float s = t.x * w00;
        s += t.y * w01;
        s += t.z * w10;
        s += t.w * w11;
        out[o + c * step] = s * keep;
    }
""",
)


def _run(kernel: object, image: np.ndarray, inputs: list[np.ndarray], extra: list[mx.array], *, nhwc: bool) -> mx.array:
    """`kernel` over the crops of `image` `[1, 3, H, W]` at `inputs[0]` (x `[P, w]`) and `inputs[1]` (y `[P, h]`)."""
    ih, iw = image.shape[-2:]
    (p, w), h = inputs[0].shape, inputs[1].shape[1]
    dims = mx.array([ih, iw, w, h, int(nhwc), int(image.dtype == np.uint8)], mx.uint32)
    shape = (p, h, w, 3) if nhwc else (p, 3, h, w)
    return kernel(  # ty: ignore[call-non-callable]
        inputs=[mx.array(image[0]), *(mx.array(a) for a in inputs), *extra, dims],
        grid=(w, h, p),
        threadgroup=(min(w, 32), min(h, 8), 1),
        output_shapes=[shape],
        output_dtypes=[mx.float32],
    )[0]


def affine(image: np.ndarray, x: np.ndarray, y: np.ndarray, *, nhwc: bool) -> mx.array:
    """The affine crop of mmpose (0..255 integers, float32) at coordinates `x` `[P, w]`, `y` `[P, h]` (`host.fixed`)."""
    return _run(_AFFINE, image, [x, y], [], nhwc=nhwc)


def unbiased(image: np.ndarray, x: np.ndarray, y: np.ndarray, inx: np.ndarray, iny: np.ndarray) -> mx.array:
    """The unbiased bilinear crop `[P, 3, h, w]` at clipped coordinates; pixels where `inx` / `iny` is False are 0."""
    unit = mx.array(np.arange(256, dtype=np.float32) / np.float32(255))
    return _run(_UNBIASED, image, [x, y, inx, iny], [unit], nhwc=False)
