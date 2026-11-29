"""PatchmatchNet on Apple MLX, written in `mlx.core` operations: `MlxPatchmatchNet(sd, dtype).scene(...)`.

The maths of `PatchmatchNet.forward` (eval, upstream's evaluation settings) for one reference view, built from the
checkpoint's state dict:

- the feature net: eleven ConvBnReLU layers (BatchNorm folded) in the run dtype, and its FPN by linearity (the 1 x 1
  output convs act before the bilinear x2 upsampling, `up2_skip` adds the lateral convs; the products of the 1 x 1 convs
  are folded in float64), one pass per chunk of views;
- three PatchMatch stages at 1/8, 1/4 and 1/2 resolution. Per stage the offset convs (dilated 3 x 3 convs, then
  float32), and five Metal kernels, ports of the CUDA kernels of `kernels/patchmatchnet`: the feature weights of the
  evaluation neighbours, the hypotheses (seeded random or perturbed, plus the propagated ones, sorted), the pixel-wise
  view weights, the matching cost (every source warped, group-correlated and put through the similarity net, one thread
  per pixel and hypothesis, no warped volume) and the adaptive cost aggregation with the softmax, the depth regression
  and the confidence. Features are `[HW, C]` in the run dtype, hypotheses and costs `[D, HW]` in float32;
- the refinement net at full resolution (the transposed convolution through `mx.conv_transpose2d`).

The seeded random initial hypotheses are drawn with numpy's Mersenne twister (what `torch.rand` of a seeded CPU
generator reads: 24 bits of each 32-bit output), so the load path needs no torch. Poses, intrinsics and the depth range
are host numpy values; nothing waits on the device inside a call.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import metal_kernel, mx
from fastforks.kernels.graph_mlx import ops
from fastforks.shared import mlx_flow as mf

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

__all__ = ["LAYOUT", "SOURCES", "MlxPatchmatchNet"]

LAYOUT = "patchmatchnet-mlx-1"
SOURCES = (Path(__file__), Path(mf.__file__))

MULTIPLE = 8  # upstream resizes to multiples of 8 (three stride-2 stages)
N_INIT = 48  # random hypotheses of the first iteration
MAX_HYPOTHESES = 64  # slots of the hypothesis and aggregation kernels
INIT_SIZES = 8  # initial hypotheses kept (one per input size)
SEED = 0  # seed of the random initial hypotheses
CHUNK = 2  # views per feature-net call
BLOCK = 128  # threads per group of the PatchMatch kernels
DIRECT_LAYERS = 5  # feature-net layers (of 3 to 16 channels) run by the direct conv kernel
EVAL = 9  # evaluation neighbours (fixed: the aggregation kernel)

_FEAT = (  # FeatureNet ConvBnReLU layers: name, stride, padding
    ("conv0", 1, 1),
    ("conv1", 1, 1),
    ("conv2", 2, 2),
    ("conv3", 1, 1),
    ("conv4", 1, 1),
    ("conv5", 2, 2),
    ("conv6", 1, 1),
    ("conv7", 1, 1),
    ("conv8", 2, 2),
    ("conv9", 1, 1),
    ("conv10", 1, 1),
)


@dataclass(frozen=True)
class Config:
    """One PatchMatch stage's settings (upstream `eval.py` defaults)."""

    stage: int
    channels: int
    groups: int
    dilation: int
    iters: int
    scale: float  # patchmatch_interval_scale
    nsample: int
    propagate: int


CONFIGS = (
    Config(1, 16, 4, 6, 1, 0.005, 8, 0),
    Config(2, 32, 8, 4, 2, 0.0125, 8, 8),
    Config(3, 64, 8, 2, 2, 0.025, 16, 16),
)


def _prop_pattern(n: int, d: int) -> list[tuple[int, int]]:
    """Upstream's propagation neighbours `(oy, ox)` of dilation `d`."""
    base = [(-d, -d), (-d, 0), (-d, d), (0, -d), (0, d), (d, -d), (d, 0), (d, d)]
    return base if n == 8 else base + [(2 * y, 2 * x) for y, x in base]  # noqa: PLR2004 - 8 or 16


def _eval_pattern(d: int) -> list[tuple[int, int]]:
    """Upstream's 9 evaluation neighbours `(oy, ox)`: the 3 x 3 grid of dilation `d - 1`."""
    e = d - 1
    return [(y, x) for y in (-e, 0, e) for x in (-e, 0, e)]


def _pattern(p: list[tuple[int, int]]) -> mx.array:
    """The pattern as `[N, 2]` float32 `(ox, oy)`."""
    return mx.array(np.array([(x, y) for y, x in p], np.float32))


# ---------------------------------------------------------------------------------------------------------------------
# Metal kernels

_HEADER = r"""
#define UR _Pragma("clang loop unroll(full)")

inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

// 1x1x1 Conv3d nets as three dense layers, BatchNorm folded: w0 [16, G], b0 [16], w1 [8, 16], b1 [8], w2 [8], b2
template <int G>
inline float mlp(const device float* w, thread const float* sim) {
    const device float* b0 = w + 16 * G;
    const device float* w1 = b0 + 16;
    const device float* b1 = w1 + 128;
    const device float* w2 = b1 + 8;
    const device float* b2 = w2 + 8;
    float h0[16];
    UR for (int o = 0; o < 16; ++o) {
        float a = b0[o];
        UR for (int i = 0; i < G; ++i) a = fma(w[o * G + i], sim[i], a);
        h0[o] = max(a, 0.0f);
    }
    float out = b2[0];
    UR for (int o = 0; o < 8; ++o) {
        float a = b1[o];
        UR for (int i = 0; i < 16; ++i) a = fma(w1[o * 16 + i], h0[i], a);
        out = fma(w2[o], max(a, 0.0f), out);
    }
    return out;
}

template <typename T, int C>
inline void load_ref(const device T* ref, size_t p, thread float* r) {
    const device vec<T, 4>* q = (const device vec<T, 4>*)(ref + p * C);
    UR for (int v = 0; v < C / 4; ++v) {
        vec<T, 4> a = q[v];
        r[4 * v] = float(a.x);
        r[4 * v + 1] = float(a.y);
        r[4 * v + 2] = float(a.z);
        r[4 * v + 3] = float(a.w);
    }
}

// per-group correlation of the bilinear sample (zero padding, pixel coordinates) of f with the reference vector
template <typename T, int C, int G>
inline void corr_sample(const device T* f, int H, int W, float x, float y, thread const float* r, thread float* sim) {
    constexpr int CG = C / G;
    UR for (int g = 0; g < G; ++g) sim[g] = 0.0f;
    if (!(x > -1.0f && x < float(W) && y > -1.0f && y < float(H))) return;
    float x0f = floor(x), y0f = floor(y);
    int x0 = int(x0f), y0 = int(y0f);
    float ax = x - x0f, ay = y - y0f;
    UR for (int c = 0; c < 4; ++c) {
        int xx = x0 + (c & 1), yy = y0 + (c >> 1);
        float wgt = ((c & 1) ? ax : 1.0f - ax) * ((c >> 1) ? ay : 1.0f - ay);
        if (xx < 0 || yy < 0 || xx >= W || yy >= H || wgt == 0.0f) continue;
        const device vec<T, 4>* q = (const device vec<T, 4>*)(f + (size_t(yy) * W + xx) * C);
        UR for (int v = 0; v < C / 4; ++v) {
            vec<T, 4> a = q[v];
            float d = float(a.x) * r[4 * v] + float(a.y) * r[4 * v + 1] + float(a.z) * r[4 * v + 2]
                    + float(a.w) * r[4 * v + 3];
            sim[(4 * v) / CG] = fma(wgt, d, sim[(4 * v) / CG]);
        }
    }
    UR for (int g = 0; g < G; ++g) sim[g] *= (1.0f / float(CG));
}

// the projected source pixel of reference pixel (px, py) at depth d; P: rotation (row-major 3x3) | translation
inline void project(const device float* P, float px, float py, float d, int H, int W,
                    thread float& x, thread float& y) {
    float rx = P[0] * px + P[1] * py + P[2];
    float ry = P[3] * px + P[4] * py + P[5];
    float rz = P[6] * px + P[7] * py + P[8];
    float X = rx * d + P[9], Y = ry * d + P[10], Z = rz * d + P[11];
    if (Z <= 1e-3f) { X = float(W); Y = float(H); Z = 1.0f; }
    x = X / Z;
    y = Y / Z;
}

// upstream's grid (x / ((W - 1) / 2) - 1) through grid_sample's unnormalisation (align_corners=False), border-clipped
inline void unnorm(float xf, float yf, int H, int W, thread float& nx, thread float& ny) {
    float gx = xf / (float(W - 1) * 0.5f) - 1.0f, gy = yf / (float(H - 1) * 0.5f) - 1.0f;
    nx = clamp(((gx + 1.0f) * float(W) - 1.0f) * 0.5f, 0.0f, float(W - 1));
    ny = clamp(((gy + 1.0f) * float(H) - 1.0f) * 0.5f, 0.0f, float(H - 1));
}

inline void bil_coef(float x, float y, int W, thread int& i00, thread int& dx, thread int& dy,
                     thread float& ax, thread float& ay) {
    int x0 = int(floor(x)), y0 = int(floor(y));
    ax = x - float(x0);
    ay = y - float(y0);
    dx = (ax > 0.0f) ? 1 : 0;
    dy = (ay > 0.0f) ? W : 0;
    i00 = y0 * W + x0;
}

inline float bil(const device float* m, int i00, int dx, int dy, float ax, float ay) {
    float v00 = m[i00], v01 = m[i00 + dx], v10 = m[i00 + dy], v11 = m[i00 + dy + dx];
    return (v00 * (1.0f - ax) + v01 * ax) * (1.0f - ay) + (v10 * (1.0f - ax) + v11 * ax) * ay;
}
"""

# feature weights fw[n, p] = sigmoid(net(group correlation of the border-sampled reference at neighbour n with ref p))
_FEAT_WEIGHT = metal_kernel(
    name="pmn_feat_weight",
    input_names=["ref", "off", "pat", "wfw", "dims"],
    output_names=["fw"],
    header=_HEADER,
    source="""
        uint p = thread_position_in_grid.x, n = thread_position_in_grid.y;
        int H = dims[0], W = dims[1], HW = H * W;
        if (int(p) >= HW) return;
        float r[C];
        load_ref<T, C>(ref, size_t(p), r);
        float px = float(int(p) % W), py = float(int(p) / W);
        const device float* o = off + size_t(p) * LD + OB + 2 * n;
        float nx, ny;
        unnorm(px + (pat[2 * n] + o[0]), py + (pat[2 * n + 1] + o[1]), H, W, nx, ny);
        float sim[G];
        corr_sample<T, C, G>(ref, H, W, nx, ny, r, sim);
        fw[size_t(n) * HW + p] = sigm(mlp<G>(wfw, sim));
    """,
)

# hypotheses [DB + P, HW], ascending: MODE 0 perturbs prev [HW] (DB samples), MODE 1 maps the random draws u [DB, HW];
# P propagated ones sample the middle base map at the propagation neighbours. par: imin, imax, interval, imin - imax
_HYPO = metal_kernel(
    name="pmn_hypo",
    input_names=["prev", "u", "off", "pat", "par", "dims"],
    output_names=["out", "xn"],
    header=_HEADER,
    source="""
        uint p = thread_position_in_grid.x;
        int H = dims[0], W = dims[1], HW = H * W;
        if (int(p) >= HW) return;
        float imin = par[0], imax = par[1], interval = par[2], span = par[3];
        float v[DB + P];
        int n = 0;
        if (MODE == 0) {
            float id = 1.0f / prev[p];
            for (int k = 0; k < DB; ++k) {
                float s = id + interval * float(k - DB / 2);
                v[n++] = 1.0f / min(max(s, imax), imin);
            }
        } else {
            for (int k = 0; k < DB; ++k) v[n++] = 1.0f / (imax + u[size_t(k) * HW + p] * span);
        }
        float px = float(int(p) % W), py = float(int(p) / W);
        for (int q = 0; q < P; ++q) {
            const device float* o = off + size_t(p) * LD + OB + 2 * q;
            float nx, ny, ax, ay;
            int i00, dx, dy;
            unnorm(px + (pat[2 * q] + o[0]), py + (pat[2 * q + 1] + o[1]), H, W, nx, ny);
            bil_coef(nx, ny, W, i00, dx, dy, ax, ay);
            int idx[4] = {i00, i00 + dx, i00 + dy, i00 + dy + dx};
            float c[4];
            for (int j = 0; j < 4; ++j) {
                if (MODE == 0) c[j] = 1.0f / min(max(1.0f / prev[idx[j]], imax), imin);
                else c[j] = 1.0f / (imax + u[size_t(DB / 2) * HW + idx[j]] * span);
            }
            v[n++] = (c[0] * (1.0f - ax) + c[1] * ax) * (1.0f - ay) + (c[2] * (1.0f - ax) + c[3] * ax) * ay;
        }
        for (int i = 1; i < n; ++i) {
            float key = v[i];
            int j = i - 1;
            while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; --j; }
            v[j + 1] = key;
        }
        for (int i = 0; i < n; ++i) {
            out[size_t(i) * HW + p] = v[i];
            xn[size_t(i) * HW + p] = (1.0f / v[i] - imax) / span;
        }
    """,
)

# view weights vw[s, p] = max over the hypotheses of sigmoid(pixel-wise net(sim_s(p, d)))
_VIEW_WEIGHT = metal_kernel(
    name="pmn_view_weight",
    input_names=["ref", "src", "proj", "ds", "wpw", "dims"],
    output_names=["vw"],
    header=_HEADER,
    source="""
        uint p = thread_position_in_grid.x, s = thread_position_in_grid.y;
        int H = dims[0], W = dims[1], HW = H * W, D = ds_shape[0];
        if (int(p) >= HW) return;
        float r[C];
        load_ref<T, C>(ref, size_t(p), r);
        float px = float(int(p) % W), py = float(int(p) / W);
        const device float* P = proj + 12 * s;
        const device T* f = src + size_t(s) * HW * C;
        float best = 0.0f;
        for (int d = 0; d < D; ++d) {
            float x, y, sim[G];
            project(P, px, py, ds[size_t(d) * HW + p], H, W, x, y);
            corr_sample<T, C, G>(f, H, W, x, y, r, sim);
            best = max(best, sigm(mlp<G>(wpw, sim)));
        }
        vw[size_t(s) * HW + p] = best;
    """,
)

# matching cost cost[d, p] = similarity net(sum_s vw_s sim_s / (1e-5 + sum_s vw_s))
_COST = metal_kernel(
    name="pmn_cost",
    input_names=["ref", "src", "proj", "ds", "vw", "wsim", "dims"],
    output_names=["cost"],
    header=_HEADER,
    source="""
        uint p = thread_position_in_grid.x, d = thread_position_in_grid.y;
        int H = dims[0], W = dims[1], HW = H * W, S = proj_shape[0];
        if (int(p) >= HW) return;
        float r[C];
        load_ref<T, C>(ref, size_t(p), r);
        float px = float(int(p) % W), py = float(int(p) / W);
        float dep = ds[size_t(d) * HW + p];
        float acc[G];
        UR for (int g = 0; g < G; ++g) acc[g] = 0.0f;
        float wsum = 1e-5f;
        for (int s = 0; s < S; ++s) {
            float x, y, sim[G];
            project(proj + 12 * s, px, py, dep, H, W, x, y);
            corr_sample<T, C, G>(src + size_t(s) * HW * C, H, W, x, y, r, sim);
            float w = vw[size_t(s) * HW + p];
            UR for (int g = 0; g < G; ++g) acc[g] = fma(sim[g], w, acc[g]);
            wsum += w;
        }
        UR for (int g = 0; g < G; ++g) acc[g] = acc[g] / wsum;
        cost[size_t(d) * HW + p] = mlp<G>(wsim, acc);
    """,
)

# adaptive spatial cost aggregation + softmax + depth regression (+ the photometric confidence), one thread per pixel.
# par: imax, imin - imax, 1 / interval scale. INV: the inverse-depth regression of the last iteration of stage 1
_AGGREGATE = metal_kernel(
    name="pmn_aggregate",
    input_names=["cost", "ds", "xn", "off", "pat", "fw", "par", "dims"],
    output_names=["dep", "conf"],
    header=_HEADER,
    source="""
        uint p = thread_position_in_grid.x;
        int H = dims[0], W = dims[1], HW = H * W, D = ds_shape[0];
        if (int(p) >= HW) return;
        float imax = par[0], span = par[1], inv_scale = par[2];
        float px = float(int(p) % W), py = float(int(p) / W);
        int i00[NB], dx[NB], dy[NB];
        float ax[NB], ay[NB], fwn[NB];
        UR for (int n = 0; n < NB; ++n) {
            const device float* o = off + size_t(p) * LD + OB + 2 * n;
            float nx, ny;
            unnorm(px + (pat[2 * n] + o[0]), py + (pat[2 * n + 1] + o[1]), H, W, nx, ny);
            bil_coef(nx, ny, W, i00[n], dx[n], dy[n], ax[n], ay[n]);
            fwn[n] = fw[size_t(n) * HW + p];
        }
        float m = -INFINITY, ssum = 0.0f, acc = 0.0f;
        float probs[64];
        for (int d = 0; d < D; ++d) {
            const device float* dm = ds + size_t(d) * HW;
            const device float* cm = cost + size_t(d) * HW;
            const device float* xm = xn + size_t(d) * HW;
            float xc = xm[p];
            float wts[NB], wsum = 0.0f, c = 0.0f;
            UR for (int n = 0; n < NB; ++n) {
                float x1 = bil(xm, i00[n], dx[n], dy[n], ax[n], ay[n]);
                float t = min(max(abs(x1 - xc) * inv_scale, 0.0f), 4.0f);
                float w = sigm(4.0f - 2.0f * t) * fwn[n];
                wts[n] = w;
                wsum += w;
            }
            UR for (int n = 0; n < NB; ++n) c += bil(cm, i00[n], dx[n], dy[n], ax[n], ay[n]) * (wts[n] / wsum);
            if (CONF) probs[d & 63] = c;
            float val = INV ? float(d) : dm[p];
            if (c > m) {
                float sc = exp(m - c);
                ssum = ssum * sc + 1.0f;
                acc = acc * sc + val;
                m = c;
            } else {
                float e = exp(c - m);
                ssum += e;
                acc = fma(e, val, acc);
            }
        }
        float e = acc / ssum;
        if (INV) {
            float imn = 1.0f / ds[size_t(D - 1) * HW + p], imx = 1.0f / ds[p];
            dep[p] = 1.0f / (imx + e / float(D - 1) * (imn - imx));
        } else {
            dep[p] = e;
        }
        if (CONF) {
            float idx = 0.0f;
            for (int d = 0; d < D; ++d) idx += float(d) * (exp(probs[d & 63] - m) / ssum);
            int k = min(max(int(idx), 0), D - 1);
            float cf = 0.0f;
            for (int j = k - 1; j <= k + 2; ++j) if (j >= 0 && j < D) cf += exp(probs[j & 63] - m) / ssum;
            conf[p] = cf;
        }
    """,
)


def _grid(hw: int, other: int) -> dict[str, Any]:
    return {"grid": (hw, other, 1), "threadgroup": (BLOCK, 1, 1)}


# a direct 3 x 3 / 5 x 5 convolution of a few channels (NHWC, OHWI weights) with the bias and the ReLU fused: one thread
# per output pixel computes every output channel. MLX's implicit GEMM pads 3 to 16 channels to its matrix tiles and is
# several times slower on the full-resolution layers of the feature net
_CONV = metal_kernel(
    name="pmn_conv",
    input_names=["x", "w", "b", "dims"],
    output_names=["out"],
    header=_HEADER,
    source="""
        int ox = int(thread_position_in_grid.x), oy = int(thread_position_in_grid.y);
        int n = int(thread_position_in_grid.z);
        int H = dims[0], W = dims[1], HO = dims[2], WO = dims[3];
        if (ox >= WO || oy >= HO) return;
        float acc[CO];
        UR for (int o = 0; o < CO; ++o) acc[o] = float(b[o]);
        const device T* in = x + size_t(n) * H * W * CI;
        for (int ky = 0; ky < K; ++ky) {
            int yy = oy * S - PD + ky;
            if (yy < 0 || yy >= H) continue;
            for (int kx = 0; kx < K; ++kx) {
                int xx = ox * S - PD + kx;
                if (xx < 0 || xx >= W) continue;
                const device T* p = in + (size_t(yy) * W + xx) * CI;
                float v[CI];
                UR for (int c = 0; c < CI; ++c) v[c] = float(p[c]);
                UR for (int o = 0; o < CO; ++o) {
                    UR for (int c = 0; c < CI; ++c)
                        acc[o] = fma(float(w[((o * K + ky) * K + kx) * CI + c]), v[c], acc[o]);
                }
            }
        }
        device T* q = out + ((size_t(n) * HO + oy) * WO + ox) * CO;
        UR for (int o = 0; o < CO; ++o) q[o] = T(RELU ? max(acc[o], 0.0f) : acc[o]);
    """,
)


def direct_conv(cv: mf.Conv, x: mx.array, *, relu: bool = True) -> mx.array:
    """`relu(cv(x))` (`cv(x)` without `relu`) of NHWC `x` through the direct kernel (`cv`: a `K x K` OHWI conv)."""
    n, h, w, ci = x.shape
    co, k = int(cv.w.shape[0]), int(cv.w.shape[1])
    s, pd = cv.stride, cv.padding
    ho, wo = (h + 2 * pd - k) // s + 1, (w + 2 * pd - k) // s + 1
    (out,) = _CONV(
        inputs=[x, cv.w, cv.b, mx.array([h, w, ho, wo], mx.int32)],
        template=[("T", x.dtype), ("CI", ci), ("CO", co), ("K", k), ("S", s), ("PD", pd), ("RELU", int(relu))],
        output_shapes=[(n, ho, wo, co)],
        output_dtypes=[x.dtype],
        grid=(wo, ho, n),
        threadgroup=(32, 4, 1),
    )
    return out


# ---------------------------------------------------------------------------------------------------------------------
# weights


def _fold(sd: Mapping[str, Any], name: str) -> tuple[np.ndarray, np.ndarray]:
    """`name.conv` (any kernel dims, flattened to `[out, -1]`) with the BatchNorm `name.bn` folded in (float64)."""
    w = mf.np64(sd[f"{name}.conv.weight"])
    w = w.reshape(w.shape[0], -1)
    s = mf.np64(sd[f"{name}.bn.weight"]) / np.sqrt(mf.np64(sd[f"{name}.bn.running_var"]) + 1e-5)
    return w * s[:, None], mf.np64(sd[f"{name}.bn.bias"]) - mf.np64(sd[f"{name}.bn.running_mean"]) * s


def _mlp(sd: Mapping[str, Any], base: str, last: str, g: int) -> mx.array:
    """The three-layer net `base` (ConvBnReLU3D(G, 16), ConvBnReLU3D(16, 8), Conv3d `last`) packed for the kernels."""

    def make() -> np.ndarray:
        w0, b0 = _fold(sd, f"{base}.conv0")
        w1, b1 = _fold(sd, f"{base}.conv1")
        w2 = mf.np64(sd[f"{base}.{last}.weight"]).reshape(-1)
        b2 = mf.np64(sd[f"{base}.{last}.bias"]).reshape(-1)
        return np.concatenate([w0.reshape(-1), b0, w1.reshape(-1), b1, w2, b2])

    return mf.put((16 * g + 16 + 128 + 8 + 8 + 1,), mx.float32, make)


def _offset_conv(sd: Mapping[str, Any], name: str, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    """A dilated offset conv: OHWI weight and bias in the run dtype."""
    o, i, kh, kw = (int(n) for n in sd[f"{name}.weight"].shape)
    w = mf.put((o, kh, kw, i), dtype, lambda: mf.np64(sd[f"{name}.weight"]).transpose(0, 2, 3, 1))
    return w, mf.put((o,), dtype, lambda: mf.np64(sd[f"{name}.bias"]))


class _Stage:
    """One PatchMatch stage: its weights and neighbour patterns."""

    def __init__(self, sd: Mapping[str, Any], cfg: Config, dtype: mx.Dtype) -> None:
        p = f"patchmatch_{cfg.stage}"
        g = cfg.groups
        self.cfg = cfg
        self.pw = _mlp(sd, f"{p}.evaluation.pixel_wise_net", "conv2", g)
        self.sim = _mlp(sd, f"{p}.evaluation.similarity_net", "similarity", g)
        self.fw = _mlp(sd, f"{p}.feature_weight_net", "similarity", g)
        self.evalc = _offset_conv(sd, f"{p}.eval_conv", dtype)
        self.propa = _offset_conv(sd, f"{p}.propa_conv", dtype) if cfg.propagate else None
        self.epat = _pattern(_eval_pattern(cfg.dilation))
        self.ppat = _pattern(_prop_pattern(cfg.propagate, cfg.dilation)) if cfg.propagate else None


def _fpn(sd: Mapping[str, Any], dtype: mx.Dtype) -> dict[str, mf.Conv]:
    """The FPN by linearity (`1 x 1` convs and the bilinear x2 upsampling commute, bilinear weights sum to 1).

    `head1..3`: the output convs on the last map; `c7a`, `c7b`: output2 / output3 after inner1 on the 1/4 map; `c4`:
    output3 after inner2 on the 1/2 map. The products are formed in float64.
    """
    memo: list[dict[str, np.ndarray]] = []

    def get() -> dict[str, np.ndarray]:
        if not memo:
            o = {i: mf.np64(sd[f"feature.output{i}.weight"])[:, :, 0, 0] for i in (1, 2, 3)}
            i1, i2 = (mf.np64(sd[f"feature.inner{i}.weight"])[:, :, 0, 0] for i in (1, 2))
            b1, b2 = (mf.np64(sd[f"feature.inner{i}.bias"]) for i in (1, 2))
            memo.append(
                {
                    "h1": o[1],
                    "h2": o[2],
                    "h3": o[3],
                    "a": o[2] @ i1,
                    "ab": o[2] @ b1,
                    "b": o[3] @ i1,
                    "bb": o[3] @ b1,
                    "c": o[3] @ i2,
                    "cb": o[3] @ b2,
                }
            )
        return memo[0]

    def one(wk: str, bk: str | None, shape: tuple[int, int]) -> mf.Conv:
        w = mf.put(shape, dtype, lambda: get()[wk])
        b = mf.put((shape[0],), dtype, (lambda: get()[bk]) if bk else (lambda: np.zeros(shape[0])))
        return mf.Conv(w, b, 1, 0)

    shape = {
        k: (int(sd[f"feature.{k}.weight"].shape[0]), int(sd[f"feature.{k}.weight"].shape[1]))
        for k in ("output1", "output2", "output3")
    }
    s7 = int(sd["feature.inner1.weight"].shape[1])
    s4 = int(sd["feature.inner2.weight"].shape[1])
    return {
        "head1": one("h1", None, shape["output1"]),
        "head2": one("h2", None, shape["output2"]),
        "head3": one("h3", None, shape["output3"]),
        "c7a": one("a", "ab", (shape["output2"][0], s7)),
        "c7b": one("b", "bb", (shape["output3"][0], s7)),
        "c4": one("c", "cb", (shape["output3"][0], s4)),
    }


def _deconv(sd: Mapping[str, Any], dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    """The refinement's transposed conv with its BatchNorm folded (output channels): MLX's `[out, kh, kw, in]`."""
    cin, cout, kh, kw = (int(n) for n in sd["upsample_net.deconv.weight"].shape)
    memo: list[tuple[np.ndarray, np.ndarray]] = []

    def get() -> tuple[np.ndarray, np.ndarray]:
        if not memo:
            w = mf.np64(sd["upsample_net.deconv.weight"])
            s = mf.np64(sd["upsample_net.bn.weight"]) / np.sqrt(mf.np64(sd["upsample_net.bn.running_var"]) + 1e-5)
            shift = mf.np64(sd["upsample_net.bn.bias"]) - mf.np64(sd["upsample_net.bn.running_mean"]) * s
            memo.append((w * s[None, :, None, None], shift))
        return memo[0]

    w = mf.put((cout, kh, kw, cin), dtype, lambda: get()[0].transpose(1, 2, 3, 0))
    return w, mf.put((cout,), dtype, lambda: get()[1])


# ---------------------------------------------------------------------------------------------------------------------
# host helpers


def rescale_intrinsics(k: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """OpenCV intrinsics `[..., 3, 3]` of an image resized by `(sx, sy)`: `c' = (c + 0.5) s - 0.5`."""
    k = k.copy()
    k[..., 0, :] *= sx
    k[..., 1, :] *= sy
    k[..., 0, 2] += 0.5 * (sx - 1)
    k[..., 1, 2] += 0.5 * (sy - 1)
    return k


def projections(k: np.ndarray, c2w: np.ndarray, scale: float) -> np.ndarray:
    """`[S, 12]` float32 rotation | translation of `K_src pose K_ref^-1` per source at a stage's scale (float64)."""
    kl = k.copy()
    kl[:, :2] *= scale
    k4 = np.tile(np.eye(4), (len(kl), 1, 1))
    k4[:, :3, :3] = kl
    pose = np.linalg.inv(c2w[1:]) @ c2w[:1]  # src from ref
    rel = k4[1:] @ pose @ np.linalg.inv(k4[:1])
    return np.concatenate([rel[:, :3, :3].reshape(-1, 9), rel[:, :3, 3]], 1).astype(np.float32)


def _nearest_index(size_in: int, size_out: int) -> np.ndarray:
    """`F.interpolate(mode="nearest")`'s source index per output position."""
    scale = np.float32(size_in) / np.float32(size_out)
    return np.minimum(np.floor(np.arange(size_out, dtype=np.float32) * scale).astype(np.int64), size_in - 1)


def _resize_confidence(conf: mx.array, size: tuple[int, int], out: tuple[int, int]) -> mx.array:
    """The flat half-resolution confidence `[h * w]` as `[*out]` (nearest, like upstream's `F.interpolate`)."""
    cmap = conf.reshape(size)
    if size == out:
        return cmap
    rows, cols = mx.array(_nearest_index(size[0], out[0])), mx.array(_nearest_index(size[1], out[1]))
    return mx.take(mx.take(cmap, rows, axis=0), cols, axis=1)


def _up2(x: mx.array, h: int, w: int) -> mx.array:
    """Nearest x2 of `[..., h * w]` rows (a flat map per leading index) -> `[..., 4 * h * w]`."""
    lead = x.shape[:-1]
    y = mx.broadcast_to(x.reshape(*lead, h, 1, w, 1), (*lead, h, 2, w, 2))
    return y.reshape(*lead, 4 * h * w)


class MlxPatchmatchNet:
    """The network on MLX: `scene(images, k, c2w, depth_range)(order)` -> depth and confidence of a reference view."""

    def __init__(self, sd: Mapping[str, Any], dtype: str) -> None:
        """Convert (or read from the conversion cache) the weights in `dtype` (`"float32"` or `"float16"`)."""
        self.dtype = mf.DTYPES[dtype]
        dt = self.dtype
        self.feat = [
            (mf.conv(sd, f"feature.{n}.conv", dt, stride=s, padding=p, bn=f"feature.{n}.bn"), n) for n, s, p in _FEAT
        ]
        self.fpn = _fpn(sd, dt)
        self.r0 = mf.conv(sd, "upsample_net.conv0.conv", dt, padding=1, bn="upsample_net.conv0.bn")
        self.r1 = mf.conv(sd, "upsample_net.conv1.conv", dt, padding=1, bn="upsample_net.conv1.bn")
        self.r2 = mf.conv(sd, "upsample_net.conv2.conv", dt, padding=1, bn="upsample_net.conv2.bn")
        self.r3 = mf.conv(sd, "upsample_net.conv3.conv", dt, padding=1, bn="upsample_net.conv3.bn")
        self.deconv = _deconv(sd, dt)
        self.res = mf.conv(sd, "upsample_net.res", dt, padding=1, bias=False)
        self.stages = [_Stage(sd, cfg, dt) for cfg in CONFIGS]
        self._init: dict[tuple[int, int], mx.array] = {}

    # ------------------------------------------------------------------ CNNs
    def features(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """FeatureNet + FPN of `[N, H, W, 3]` (run dtype): the maps of stages 1, 2 and 3 (`[N, h, w, C]`)."""
        taps: dict[int, mx.array] = {}
        for i, (cv, _) in enumerate(self.feat):
            x = direct_conv(cv, x) if i < DIRECT_LAYERS else mf.relu(cv(x))
            if i in (4, 7):
                taps[i] = x
        f = self.fpn
        f3 = f["head1"](x)
        f2 = ops.up2_skip(f["head2"](x), f["c7a"](taps[7]), relu=False)
        t3 = ops.up2_skip(f["head3"](x), f["c7b"](taps[7]), relu=False)
        f1 = ops.up2_skip(t3, f["c4"](taps[4]), relu=False)
        return f1, f2, f3

    def refine(
        self, img: mx.array, depth0: mx.array, size: tuple[int, int], drange: tuple[np.float32, np.float32]
    ) -> mx.array:
        """The refinement net: the half-resolution depth `[h / 2 * w / 2]` and the image `[1, h, w, 3]` -> depth."""
        dt = self.dtype
        h, w = size
        dmin, dmax = drange
        span = float(dmax - dmin)
        dmin = float(dmin)
        dn = ((depth0 - dmin) / span).reshape(1, h // 2, w // 2, 1)
        c0 = direct_conv(self.r0, img)
        d = direct_conv(self.r1, dn.astype(dt))
        d = direct_conv(self.r2, d)
        dw, db = self.deconv
        d = mf.relu(mx.conv_transpose2d(d, dw, stride=2, padding=1, output_padding=1) + db)
        res = direct_conv(self.res, direct_conv(self.r3, mx.concatenate([d, c0], axis=-1)), relu=False)
        up = _up2(dn.reshape(1, (h // 2) * (w // 2)), h // 2, w // 2).reshape(1, h, w, 1)
        return (up + res.astype(mx.float32)) * span + dmin

    # ------------------------------------------------------------------ PatchMatch
    def random_init(self, h: int, w: int) -> mx.array:
        """Upstream's first-iteration draws `[48, h * w]`: `(rand + k) / 48` of a seeded CPU generator (cached)."""
        key = (h, w)
        if key in self._init:
            self._init[key] = self._init.pop(key)  # most recently used last
            return self._init[key]
        if len(self._init) >= INIT_SIZES:
            del self._init[next(iter(self._init))]
        raw = np.random.RandomState(SEED).randint(0, 2**32, size=N_INIT * h * w, dtype=np.uint32)
        r = (raw & 0xFFFFFF).astype(np.float32) * np.float32(2.0**-24)
        u = (r.reshape(N_INIT, h * w) + np.arange(N_INIT, dtype=np.float32)[:, None]) / np.float32(N_INIT)
        self._init[key] = mx.array(u)
        return self._init[key]

    def offsets(self, st: _Stage, x: mx.array) -> tuple[mx.array | None, mx.array]:
        """The propagation and evaluation offsets `[hw, 2N]` (float32) of the reference features `[1, h, w, C]`."""
        d = st.cfg.dilation

        def conv(wb: tuple[mx.array, mx.array]) -> mx.array:
            y = mx.conv2d(x, wb[0], stride=1, padding=d, dilation=d) + wb[1]
            return y.astype(mx.float32).reshape(-1, wb[0].shape[0])

        return (conv(st.propa) if st.propa is not None else None), conv(st.evalc)

    def stage(  # noqa: PLR0913, PLR0917 - the stage state
        self,
        st: _Stage,
        f: mx.array,
        proj: mx.array,
        rng: tuple[np.float32, np.float32, np.float32, np.float32],
        depth: mx.array | None,
        vw: mx.array | None,
        *,
        last: bool,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """One stage on the features `[N, h, w, C]` (reference first): depth `[hw]`, view weights, confidence."""
        cfg = st.cfg
        n, h, w, c = f.shape
        hw, g = h * w, cfg.groups
        ref, src = f[0].reshape(hw, c), f[1:].reshape(n - 1, hw, c)
        dims = mx.array([h, w], mx.int32)
        poff, eoff = self.offsets(st, f[:1])
        tmpl = [("T", f.dtype), ("C", c), ("G", g)]
        elen = eoff.shape[1]
        (fw,) = _FEAT_WEIGHT(
            inputs=[ref, eoff, st.epat, st.fw, dims],
            template=[*tmpl, ("LD", elen), ("OB", 0)],
            output_shapes=[(EVAL, hw)],
            output_dtypes=[mx.float32],
            **_grid(hw, EVAL),
        )
        imin, imax, span, scale_inv = rng
        base = mx.zeros((16,), mx.float32)  # an unused input (a one-element array is passed as `constant`)
        conf = None
        for it in range(1, cfg.iters + 1):
            final = cfg.stage == 1 and it == cfg.iters
            n_prop = cfg.propagate if poff is not None and not final else 0
            db = N_INIT if depth is None else cfg.nsample
            if db + n_prop > MAX_HYPOTHESES:
                msg = f"PatchmatchNet: {db + n_prop} hypotheses at stage {cfg.stage}; the kernels hold {MAX_HYPOTHESES}"
                raise ValueError(msg)
            par = mx.array(np.array([imin, imax, np.float32(span * np.float32(cfg.scale)), span], np.float32))
            ds, xn = _HYPO(
                inputs=[base if depth is None else depth, self.random_init(h, w) if depth is None else base,
                        poff if n_prop else base, st.ppat if n_prop else base, par, dims],
                template=[
                    ("MODE", int(depth is None)),
                    ("DB", db),
                    ("P", n_prop),
                    ("LD", 2 * cfg.propagate),
                    ("OB", 0),
                ],
                output_shapes=[(db + n_prop, hw)] * 2,
                output_dtypes=[mx.float32] * 2,
                grid=(hw, 1, 1), threadgroup=(BLOCK, 1, 1),
            )  # fmt: skip
            if vw is None:
                (vw,) = _VIEW_WEIGHT(
                    inputs=[ref, src, proj, ds, st.pw, dims],
                    template=tmpl,
                    output_shapes=[(n - 1, hw)],
                    output_dtypes=[mx.float32],
                    **_grid(hw, n - 1),
                )
            (cost,) = _COST(
                inputs=[ref, src, proj, ds, vw, st.sim, dims],
                template=tmpl,
                output_shapes=[(db + n_prop, hw)],
                output_dtypes=[mx.float32],
                **_grid(hw, db + n_prop),
            )
            want_conf = last and it == cfg.iters
            apar = mx.array(np.array([imax, span, np.float32(scale_inv) / np.float32(cfg.scale)], np.float32))
            depth, cf = _AGGREGATE(
                inputs=[cost, ds, xn, eoff, st.epat, fw, apar, dims],
                template=[("NB", EVAL), ("LD", elen), ("OB", 0), ("INV", int(final)), ("CONF", int(want_conf))],
                output_shapes=[(hw,), (hw if want_conf else 1,)],
                output_dtypes=[mx.float32, mx.float32],
                grid=(hw, 1, 1), threadgroup=(BLOCK, 1, 1),
            )  # fmt: skip
            if want_conf:
                conf = cf
        if depth is None or vw is None:
            msg = "PatchmatchNet: a stage without iterations"
            raise RuntimeError(msg)
        return depth, vw, conf

    # ------------------------------------------------------------------ scene
    def scene(
        self, images: mx.array, intrinsics: np.ndarray, cam_to_world: np.ndarray, depth_range: np.ndarray
    ) -> Callable[[Sequence[int] | None], dict[str, mx.array]]:
        """The scene's views `[N, 3, H, W]` (float32, [0, 1]) and cameras -> `predict(order)` per reference view.

        `order`: the view indices with the reference first (`None`: the input order). The returned maps are `[1, H, W]`
        float32 (unevaluated).
        """
        mf.options(half_wino_f32=False)
        n, _, h0, w0 = images.shape
        h, w = round(h0 / MULTIPLE) * MULTIPLE, round(w0 / MULTIPLE) * MULTIPLE
        x = images.transpose(0, 2, 3, 1)
        if (h, w) != (h0, w0):
            x = ops.bilinear_nhwc(x, (h, w), (h0 / h, w0 / w), align=False)
        x = x.astype(self.dtype)
        parts: list[tuple[mx.array, mx.array, mx.array]] = []
        for i in range(0, n, CHUNK):
            out = self.features(x[i : i + CHUNK])
            mx.eval(out)
            parts.append(out)
        feats = [parts[0][j] if len(parts) == 1 else mx.concatenate([p[j] for p in parts]) for j in range(3)]
        k0 = np.asarray(intrinsics, np.float64)
        c0 = np.asarray(cam_to_world, np.float64)
        dmin, dmax = np.float32(depth_range[0]), np.float32(depth_range[1])
        imin, imax = np.float32(1.0) / dmin, np.float32(1.0) / dmax
        span = np.float32(imin - imax)
        if (h, w) != (h0, w0):
            k0 = rescale_intrinsics(k0, w / w0, h / h0)

        def predict(order: Sequence[int] | None) -> dict[str, mx.array]:
            mf.options(half_wino_f32=False)
            fo, xr, k, c2w = feats, x[:1], k0, c0
            if order is not None:
                idx = mx.array(list(order), mx.int32)
                fo, xr = [mx.take(f, idx, axis=0) for f in feats], x[order[0] : order[0] + 1]
                k, c2w = k0[list(order)], c0[list(order)]
            depth = vw = conf = None
            scale = 0.125
            for i in (3, 2, 1):
                proj = mx.array(projections(k, c2w, scale))
                scale *= 2.0
                st = self.stages[i - 1]
                depth, vw, conf = self.stage(
                    st, fo[i - 1], proj, (imin, imax, span, np.float32(1.0)), depth, vw, last=i == 1
                )
                if i > 1:
                    hh, ww = fo[i - 1].shape[1], fo[i - 1].shape[2]
                    depth, vw = _up2(depth, hh, ww), _up2(vw, hh, ww)
            if conf is None or depth is None:
                msg = "PatchmatchNet: the last stage returned no depth / confidence"
                raise RuntimeError(msg)
            out = self.refine(xr, depth, (h, w), (dmin, dmax))
            if (h, w) != (h0, w0):
                out = ops.bilinear_nhwc(out, (h0, w0), (h / h0, w / w0), align=False)
            cmap = _resize_confidence(conf, (h // 2, w // 2), (h0, w0))
            return {"depth": out.reshape(1, h0, w0), "confidence": cmap.reshape(1, h0, w0)}

        return predict
