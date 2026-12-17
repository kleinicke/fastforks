"""GIMM-VFI-R on Apple MLX, written in `mlx.core` operations: two frames and a time -> the frame (`Net`).

`model._interpolate` for one time, channels last, in stages that never meet:

- the encoders: the feature encoder one image at a time (instance norms from float32 statistics, the convolutions
  before them without bias), the context encoder with its batch norms folded, both frames in one batch;
- RAFT in both directions as one batch of two (the queries `[f0; f1]` against the pyramids of `[f1; f0]`), one compiled
  update step (`graph_mlx.ops.corr_windows` reads the correlation windows, no volume exists). The GRU convolutions over
  `[hidden, context, motion]` split by input: the context part is convolved once, the z and r convolutions are one;
- the flow at time t: the splatting weights, the flow encoder, the splat of the latents (`_SPLAT`, float32 atomic
  adds), the residual convolutions and the SIREN (float32, in row chunks);
- the AMT-style synthesis: the 1/4-scale decoder, the two update blocks on the bidirectional correlation lookup and
  the full-size decoder, whose input (`_stack`) and combine (`_COMBINE`: the three flows' warps, the masks and the
  residuals) run in row bands with the halo of its 17 chained 3 x 3 and the two 7 x 7 convolutions. Its wide 3 x 3
  convolutions (`_WIDE`, most of a call's time) are `conv_mlx`'s Winograd F(4, 3) kernel, which takes less time than
  `mx.conv2d` in both dtypes and is no less exact than MLX's float16 one.

The flows, the warps, the splat, the SIREN and the combine are float32, the features and convolutions the runner's
dtype (as `model.Portable`), except the first flow convolutions (7 x 7 on 2 or 4 channels), which stay float32.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import numpy as np

from fastforks._core.mlx import metal_kernel, mx
from fastforks.kernels.conv_mlx import ops as conv_ops
from fastforks.kernels.graph_mlx import ops

__all__ = ["LAYOUT", "Net", "fp32", "prepare"]

LAYOUT = "v1"  # version of `prepare`'s parameter layout (for the conversion cache's file name)

_LEVELS, _RADIUS = 4, 4  # the correlation pyramids (RAFT and the bidirectional lookup)
_CONV_HALO = 17  # rows the full-size decoder's convolution chain reads beyond a band (17 3 x 3 convolutions)
_COMB_HALO = 6  # ... and the two 7 x 7 convolutions of the combine
_BAND = 1 << 18  # pixels of a band of the full-size decoder (batch not counted)
_HYPO = 1 << 18  # pixels of a chunk of the SIREN
_STACK_PAD = 288  # the full-size decoder's first convolution input: 273 channels, zero padded
_SPARE = 8
# the full-size decoder's 256-channel 3 x 3 convolutions (and its 288 -> 256 input and 256 -> 32 output ones)
_WIDE = ("fd.k0", "fd.k4", *(f"fd.r{i}.c{k}" for i in range(3) for k in (1, 3, 5)))


def fp32(key: str) -> bool:
    """The parameters kept in float32: the first flow convolutions, the SIREN and the splatting weights' scales."""
    return key.startswith("hy.") or key == "alpha" or key.split(".")[1:2] == ["f1"]


# parameters -------------------------------------------------------------------------------------------------------


def _f64(t: Any) -> np.ndarray:  # noqa: ANN401 - a torch tensor
    return t.detach().float().numpy().astype(np.float64)


def _ohwi(w: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(w.transpose(0, 2, 3, 1))


def _lin(w: np.ndarray) -> np.ndarray:
    """A 1 x 1 convolution's weight `[O, I, 1, 1]` as the matrix `[I, O]`."""
    return np.ascontiguousarray(w[:, :, 0, 0].T)


def _put(p: dict[str, np.ndarray], name: str, conv: Any, *, pad_out: int = 0, pad_in: int = 0) -> None:  # noqa: ANN401
    """A `Conv2d`: `{name}.w` (`[O, kh, kw, I]`, or `[I, O]` for 1 x 1) and `{name}.b`; zero channels appended."""
    w, b = _f64(conv.weight), _f64(conv.bias)
    w = np.pad(w, [(0, pad_out), (0, pad_in), (0, 0), (0, 0)])
    p[f"{name}.w"] = _lin(w) if w.shape[2:] == (1, 1) else _ohwi(w)
    p[f"{name}.b"] = np.pad(b, (0, pad_out))


def _prelu(p: dict[str, np.ndarray], name: str, seq: Any, **pad: int) -> None:  # noqa: ANN401 - `convrelu`
    _put(p, name, seq[0], **pad)
    p[f"{name}.a"] = _f64(seq[1].weight)


def _folded(p: dict[str, np.ndarray], name: str, conv: Any, bn: Any, *, bias: bool = True) -> None:  # noqa: ANN401
    """A `Conv2d` and the `BatchNorm2d` after it as one convolution."""
    w, b = _f64(conv.weight), _f64(conv.bias)
    k = _f64(bn.weight) / np.sqrt(_f64(bn.running_var) + bn.eps)
    w, b = w * k[:, None, None, None], (b - _f64(bn.running_mean)) * k + _f64(bn.bias)
    p[f"{name}.w"] = _lin(w) if w.shape[2:] == (1, 1) else _ohwi(w)
    if bias:
        p[f"{name}.b"] = b


def _encoder(p: dict[str, np.ndarray], pre: str, enc: Any, *, batch_norm: bool) -> None:  # noqa: ANN401
    """`BasicEncoder`: instance norms (the convolutions before them without bias) or folded batch norms."""

    def unit(name: str, conv: Any, norm: Any) -> None:  # noqa: ANN401
        if batch_norm:
            _folded(p, name, conv, norm)
        else:
            w = _f64(conv.weight)
            p[f"{name}.w"] = _lin(w) if w.shape[2:] == (1, 1) else _ohwi(w)

    unit(f"{pre}.s", enc.conv1, enc.norm1)
    for li, layer in enumerate((enc.layer1, enc.layer2, enc.layer3), 1):
        for j, blk in enumerate(layer):
            unit(f"{pre}.{li}{j}.c1", blk.conv1, blk.norm1)
            unit(f"{pre}.{li}{j}.c2", blk.conv2, blk.norm2)
            if blk.downsample is not None:
                unit(f"{pre}.{li}{j}.d", blk.downsample[0], blk.downsample[1])
    _put(p, f"{pre}.o", enc.conv2)


def _gru(p: dict[str, np.ndarray], name: str, convs: tuple[Any, Any, Any]) -> None:
    """One pass of `SepConvGRU`: `[h | motion]` weights of z+r and q, and the context part (with the biases)."""
    wz, wr, wq = (_f64(c.weight) for c in convs)  # [128, h 128 | inp 128 | motion 128, kh, kw]

    def loop(w: np.ndarray) -> np.ndarray:
        return _ohwi(np.concatenate([w[:, :128], w[:, 256:384]], axis=1))

    p[f"{name}.zr"] = np.concatenate([loop(wz), loop(wr)])
    p[f"{name}.q"] = loop(wq)
    p[f"{name}.ctx.w"] = _ohwi(np.concatenate([w[:, 128:256] for w in (wz, wr, wq)]))
    p[f"{name}.ctx.b"] = np.concatenate([_f64(c.bias) for c in convs])


def _raft(p: dict[str, np.ndarray], ub: Any) -> None:  # noqa: ANN401 - `BasicUpdateBlock`
    e = ub.encoder
    _put(p, "ub.c1", e.convc1)
    _put(p, "ub.c2", e.convc2)
    _put(p, "ub.f1", e.convf1)
    _put(p, "ub.f2", e.convf2)
    _put(p, "ub.m", e.conv, pad_out=128 - e.conv.out_channels)
    g = ub.gru
    _gru(p, "ub.g1", (g.convz1, g.convr1, g.convq1))
    _gru(p, "ub.g2", (g.convz2, g.convr2, g.convq2))
    _put(p, "ub.fh1", ub.flow_head.conv1)
    _put(p, "ub.fh2", ub.flow_head.conv2)
    _put(p, "ub.mk1", ub.mask[0])
    p["ub.mk2.w"] = 0.25 * _lin(_f64(ub.mask[2].weight))
    p["ub.mk2.b"] = 0.25 * _f64(ub.mask[2].bias)


def _update4(p: dict[str, np.ndarray], name: str, blk: Any) -> None:  # noqa: ANN401 - `BasicUpdateBlock` (AMT)
    _put(p, f"{name}.c1", blk.convc1)
    _put(p, f"{name}.c2", blk.convc2)
    _put(p, f"{name}.f1", blk.convf1)
    _put(p, f"{name}.f2", blk.convf2)
    _put(p, f"{name}.cv", blk.conv, pad_out=-blk.conv.out_channels % 32)
    _put(p, f"{name}.g1", blk.gru[0])
    _put(p, f"{name}.g2", blk.gru[2])
    w = np.concatenate([_f64(blk.feat_head[0].weight), _f64(blk.flow_head[0].weight)])  # both read the GRU's output
    p[f"{name}.h.w"] = _ohwi(w)
    p[f"{name}.h.b"] = np.concatenate([_f64(blk.feat_head[0].bias), _f64(blk.flow_head[0].bias)])
    _put(p, f"{name}.fe", blk.feat_head[2])
    _put(p, f"{name}.fl", blk.flow_head[2])


def _resblock(p: dict[str, np.ndarray], name: str, rb: Any) -> None:  # noqa: ANN401 - `ResBlock`
    for k in range(1, 5):
        _prelu(p, f"{name}.c{k}", getattr(rb, f"conv{k}"))
    _put(p, f"{name}.c5", rb.conv5)
    p[f"{name}.p"] = _f64(rb.prelu.weight)


def _decoder(p: dict[str, np.ndarray], name: str, dec: Any, *, pad_in: int, pad_out: int) -> None:  # noqa: ANN401
    """`NewInitDecoder` / `NewMultiFlowDecoder`: the upsampler, the convolution block (padded input and output)."""
    ups = [m for m in dec.upsample if m.__class__.__name__ != "PixelShuffle"]  # five convrelu, 1 x 1, norm, ReLU
    for i, seq in enumerate(ups[:5]):
        _prelu(p, f"{name}.u{i}", seq)
    _folded(p, f"{name}.uo", ups[5], ups[6])
    cb = dec.convblock
    _prelu(p, f"{name}.k0", cb[0], pad_in=pad_in)
    for i in range(3):
        _resblock(p, f"{name}.r{i}", cb[1 + i])
    _put(p, f"{name}.k4", cb[4], pad_out=pad_out)


def _hyponet(p: dict[str, np.ndarray], hn: Any) -> None:  # noqa: ANN401 - `HypoNet`
    """The SIREN's layers: the weights normalised over their input rows, the bias row split off."""
    for i in range(hn.config.n_layer):
        wb = _f64(hn.params_dict[f"linear_wb{i}"])
        w = wb[:-1]
        if hn.normalize_weight:
            w = w / np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-12)
        p[f"hy.w{i}"], p[f"hy.b{i}"] = w, wb[-1]
    p["hy.ob"] = np.asarray(float(hn.output_bias.detach() if hasattr(hn.output_bias, "detach") else hn.output_bias))


def prepare(net: Any) -> dict[str, mx.array]:  # noqa: ANN401 - `GIMMVFI_R`, eval, float32, on the CPU
    """The float32 parameters of the MLX network, from the PyTorch one (channels last)."""
    p: dict[str, np.ndarray] = {}
    raft = net.flow_estimator
    _encoder(p, "f", raft.fnet, batch_norm=False)
    _encoder(p, "c", raft.cnet, batch_norm=True)
    _raft(p, raft.update_block)
    _put(p, "pj2", net.amt_second_last_cproj)
    _put(p, "pj3", net.amt_last_cproj)
    _put(p, "pf", net.amt_fproj)
    _decoder(p, "id", net.amt_init_decoder, pad_in=0, pad_out=-net.amt_init_decoder.convblock[4].out_channels % 32)
    _decoder(p, "fd", net.amt_final_decoder, pad_in=_STACK_PAD - 273, pad_out=8)
    _update4(p, "ul", net.amt_update4_low)
    _update4(p, "uh", net.amt_update4_high)
    comb = net.amt_comb_block
    _put(p, "cb.1", comb[0])
    p["cb.a"] = _f64(comb[1].weight)
    _put(p, "cb.2", comb[2])
    ce, rc = net.cnn_encoder, net.res_conv
    _put(p, "ce.0", ce[0])
    _put(p, "ce.1", ce[1])
    for i in range(3):
        _put(p, f"ce.l{i}.a", ce[3 + i].layers[0])
        _put(p, f"ce.l{i}.b", ce[3 + i].layers[2])
    _put(p, "ce.o", ce[7])
    _put(p, "rc.0", rc[0])
    _put(p, "rc.1", rc[1])
    _put(p, "rc.l0.a", rc[3].layers[0])
    _put(p, "rc.l0.b", rc[3].layers[2])
    _put(p, "rc.o", rc[5])
    _hyponet(p, net.hyponet)
    p["alpha"] = np.array([float(net.alpha_v.detach()), float(net.alpha_fe.detach())])
    return {k: mx.array(np.ascontiguousarray(v, dtype=np.float32)) for k, v in p.items()}


# kernels ----------------------------------------------------------------------------------------------------------

_HEADER = """
struct Tap { int o00, o01, o10, o11; float w00, w01, w10, w11; };

// the bilinear taps (border, pixel + flow) of the pixel (ox, oy) of an h x w map: offsets and weights
inline Tap tap(float fx, float fy, int ox, int oy, int h, int w) {
    float ix = clamp(float(ox) + fx, 0.0f, float(w - 1));
    float iy = clamp(float(oy) + fy, 0.0f, float(h - 1));
    int x0 = min(int(ix), w - 1), y0 = min(int(iy), h - 1);
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float wx = ix - float(x0), wy = iy - float(y0);
    Tap t;
    t.o00 = y0 * w + x0; t.o01 = y0 * w + x1; t.o10 = y1 * w + x0; t.o11 = y1 * w + x1;
    t.w00 = (1.0f - wy) * (1.0f - wx); t.w01 = (1.0f - wy) * wx; t.w10 = wy * (1.0f - wx); t.w11 = wy * wx;
    return t;
}
"""

# One thread: 4 channels (or one, when C is no multiple of 4) of one pixel; the channel group is the fastest grid axis.
_WARP = metal_kernel(
    name="gimm_warp",
    input_names=["x", "fl", "d"],
    output_names=["out"],
    header=_HEADER,
    source="""
        // sample n of `out` (rows [oy0, oy0 + rows) of an h x w map) = sample (n + shift) % NS of `x` read at the flow
        // `fl` of sample n
        const int N = d[0], NS = d[1], shift = d[2], h = d[3], w = d[4], C = d[5], rows = d[6], oy0 = d[7];
        int g = thread_position_in_grid.x, ox = thread_position_in_grid.y, z = thread_position_in_grid.z;
        int n = z % N, oy = z / N;
        const bool quad = (C % 4) == 0;
        if (ox >= w || oy >= rows || (quad ? 4 * g >= C : g >= C)) return;
        size_t at = (size_t(n) * rows + oy) * w + ox;
        Tap t = tap(fl[2 * at], fl[2 * at + 1], ox, oy + oy0, h, w);
        const device T* base = x + size_t((n + shift) % NS) * h * w * C;
        if (quad) {
            float4 p00 = float4(vec<T, 4>(((const device packed_vec<T, 4>*)(base + size_t(t.o00) * C))[g]));
            float4 p01 = float4(vec<T, 4>(((const device packed_vec<T, 4>*)(base + size_t(t.o01) * C))[g]));
            float4 p10 = float4(vec<T, 4>(((const device packed_vec<T, 4>*)(base + size_t(t.o10) * C))[g]));
            float4 p11 = float4(vec<T, 4>(((const device packed_vec<T, 4>*)(base + size_t(t.o11) * C))[g]));
            float4 r = t.w00 * p00 + t.w01 * p01 + t.w10 * p10 + t.w11 * p11;
            ((device packed_vec<T, 4>*)(out + at * C))[g] = vec<T, 4>(r);
        } else {
            float r = t.w00 * float(base[size_t(t.o00) * C + g]) + t.w01 * float(base[size_t(t.o01) * C + g])
                + t.w10 * float(base[size_t(t.o10) * C + g]) + t.w11 * float(base[size_t(t.o11) * C + g]);
            out[at * C + g] = T(r);
        }
    """,
)

_RESIZE = metal_kernel(
    name="gimm_resize",
    input_names=["x", "r", "d"],
    output_names=["out"],
    source="""
        // F.interpolate(bilinear, align_corners=False) of an ih x iw map by the ratios r = (in / out rows, columns),
        // rows [oy0, oy0 + rows) of the output (width OW)
        const int N = d[0], ih = d[1], iw = d[2], C = d[3], OW = d[4], rows = d[5], oy0 = d[6];
        int c = thread_position_in_grid.x, ox = thread_position_in_grid.y, z = thread_position_in_grid.z;
        int n = z % N, oy = z / N;
        if (c >= C || ox >= OW || oy >= rows) return;
        float sy = max((float(oy + oy0) + 0.5f) * r[0] - 0.5f, 0.0f);
        float sx = max((float(ox) + 0.5f) * r[1] - 0.5f, 0.0f);
        int y0 = min(int(sy), ih - 1), x0 = min(int(sx), iw - 1);
        int y1 = min(y0 + 1, ih - 1), x1 = min(x0 + 1, iw - 1);
        float wy = sy - float(y0), wx = sx - float(x0);
        const device T* p = x + size_t(n) * ih * iw * C + c;
        float top = float(p[(size_t(y0) * iw + x0) * C]) * (1.0f - wx) + float(p[(size_t(y0) * iw + x1) * C]) * wx;
        float bot = float(p[(size_t(y1) * iw + x0) * C]) * (1.0f - wx) + float(p[(size_t(y1) * iw + x1) * C]) * wx;
        out[((size_t(n) * rows + oy) * OW + ox) * C + c] = T(top * (1.0f - wy) + bot * wy);
    """,
)

_SPLAT = metal_kernel(
    name="gimm_splat",
    input_names=["x", "wt", "fl", "d"],
    output_names=["out"],
    atomic_outputs=True,
    source="""
        // softsplat "linear": every source pixel adds [x * wt, wt] times the bilinear weights to the four integer
        // neighbours of (pixel + flow) inside the image (non-finite targets are skipped); out is [N, h, w, C + 1]
        const int N = d[0], h = d[1], w = d[2], C = d[3];
        int ox = thread_position_in_grid.x, oy = thread_position_in_grid.y, n = thread_position_in_grid.z;
        if (ox >= w || oy >= h || n >= N) return;
        size_t at = (size_t(n) * h + oy) * w + ox;
        float fx = float(ox) + fl[2 * at], fy = float(oy) + fl[2 * at + 1];
        if (!(fabs(fx) < 1.0e7f && fabs(fy) < 1.0e7f)) return;
        float xf = floor(fx), yf = floor(fy);
        int x0 = int(xf), y0 = int(yf);
        float x1f = xf + 1.0f, y1f = yf + 1.0f;
        float wgt[4] = {(x1f - fx) * (y1f - fy), (fx - xf) * (y1f - fy), (x1f - fx) * (fy - yf), (fx - xf) * (fy - yf)};
        float m = wt[at];
        const device T* src = x + at * C;
        device atomic<float>* base = out + size_t(n) * h * w * (C + 1);
        for (int k = 0; k < 4; ++k) {
            int cx = x0 + (k & 1), cy = y0 + (k >> 1);
            if (cx < 0 || cx >= w || cy < 0 || cy >= h) continue;
            device atomic<float>* o = base + (size_t(cy) * w + cx) * (C + 1);
            float a = wgt[k] * m;
            for (int c = 0; c < C; ++c) atomic_fetch_add_explicit(o + c, a * float(src[c]), memory_order_relaxed);
            atomic_fetch_add_explicit(o + C, a, memory_order_relaxed);
        }
    """,
)

_COMBINE = metal_kernel(
    name="gimm_combine",
    input_names=["co", "fl", "mk", "img", "d"],
    output_names=["iw", "mean"],
    header=_HEADER,
    source="""
        // `multi_flow_combine` before its convolutions, for rows [c0, c0 + nr) of an H x W frame pair: from the
        // convolution block's output `co` (stride 32: flow deltas 0..11, mask deltas 12..14, residuals 15..23) the
        // three flows, masks and residuals; iw = mask * warp(img0) + (1 - mask) * warp(img1) + residual (9 channels)
        // and its mean over the three flows. `fl` holds both frames' base flows [2B, nr, W, 2], `mk` the mask.
        const int B = d[0], nr = d[1], W = d[2], H = d[3], c0 = d[4];
        int ox = thread_position_in_grid.x, oy = thread_position_in_grid.y, b = thread_position_in_grid.z;
        if (ox >= W || oy >= nr || b >= B) return;
        size_t px = (size_t(b) * nr + oy) * W + ox;
        size_t q1 = (size_t(b + B) * nr + oy) * W + ox;
        float f0x = fl[2 * px], f0y = fl[2 * px + 1], f1x = fl[2 * q1], f1y = fl[2 * q1 + 1];
        float m0 = mk[px];
        const device float* i0 = img + size_t(b) * H * W * 3;
        const device float* i1 = img + size_t(b + B) * H * W * 3;
        const device T* o = co + px * 32;
        float acc[3] = {0.0f, 0.0f, 0.0f};
        for (int k = 0; k < 3; ++k) {
            float m = 1.0f / (1.0f + exp(-(float(o[12 + k]) + m0)));
            Tap t0 = tap(f0x + float(o[2 * k]), f0y + float(o[2 * k + 1]), ox, oy + c0, H, W);
            Tap t1 = tap(f1x + float(o[6 + 2 * k]), f1y + float(o[6 + 2 * k + 1]), ox, oy + c0, H, W);
            for (int ch = 0; ch < 3; ++ch) {
                float a = t0.w00 * i0[t0.o00 * 3 + ch] + t0.w01 * i0[t0.o01 * 3 + ch]
                    + t0.w10 * i0[t0.o10 * 3 + ch] + t0.w11 * i0[t0.o11 * 3 + ch];
                float c = t1.w00 * i1[t1.o00 * 3 + ch] + t1.w01 * i1[t1.o01 * 3 + ch]
                    + t1.w10 * i1[t1.o10 * 3 + ch] + t1.w11 * i1[t1.o11 * 3 + ch];
                float v = m * a + (1.0f - m) * c + float(o[15 + 3 * k + ch]);
                iw[px * 9 + 3 * k + ch] = T(v);
                acc[ch] += v;
            }
        }
        for (int ch = 0; ch < 3; ++ch) mean[px * 3 + ch] = acc[ch] * (1.0f / 3.0f);
    """,
)

_TILE = (16, 4, 2)  # threads per threadgroup: channel groups, pixel columns, rows x batch
_TILE_PIXELS = (32, 4, 1)  # ... of the kernels with a thread per pixel: columns, rows, batch


def _grid(shape: tuple[int, int, int], tile: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(-(-n // t) * t for n, t in zip(shape, tile, strict=True))  # ty: ignore[invalid-return-type]


def _warp(x: mx.array, fl: mx.array, *, shift: int = 0, oy0: int = 0) -> mx.array:
    """`x` `[NS, h, w, C]` sampled bilinearly (border) at pixel + `fl` `[N, rows, w, 2]` (float32).

    Sample n reads sample `(n + shift) % NS`; `fl` holds the rows `[oy0, oy0 + rows)` of the map.
    """
    ns, h, w, c = x.shape
    n, rows = fl.shape[0], fl.shape[1]
    vec = c % 4 == 0
    return _WARP(
        inputs=[x, fl, mx.array([n, ns, shift, h, w, c, rows, oy0], dtype=mx.int32)],
        template=[("T", x.dtype)],
        grid=_grid((c // 4 if vec else c, w, rows * n), _TILE),
        threadgroup=_TILE,
        output_shapes=[(n, rows, w, c)],
        output_dtypes=[x.dtype],
    )[0]


def _resize_rows(x: mx.array, scale: int, y0: int, y1: int) -> mx.array:
    """Rows `[y0, y1)` of `F.interpolate(x, scale_factor=scale, mode="bilinear")` of `[N, h, w, C]`."""
    n, h, w, c = x.shape
    return _RESIZE(
        inputs=[
            x,
            mx.array([1.0 / scale, 1.0 / scale], dtype=mx.float32),
            mx.array([n, h, w, c, scale * w, y1 - y0, y0, 0], dtype=mx.int32),
        ],
        template=[("T", x.dtype)],
        grid=_grid((c, scale * w, (y1 - y0) * n), _TILE),
        threadgroup=_TILE,
        output_shapes=[(n, y1 - y0, scale * w, c)],
        output_dtypes=[x.dtype],
    )[0]


def _splat(x: mx.array, wt: mx.array, fl: mx.array) -> mx.array:
    """The sums `[N, h, w, C + 1]` (float32) of `x` `[N, h, w, C]` weighted by `wt` `[N, h, w, 1]` splatted by `fl`."""
    n, h, w, c = x.shape
    return _SPLAT(
        inputs=[x, wt, fl, mx.array([n, h, w, c, 0, 0, 0, 0], dtype=mx.int32)],
        template=[("T", x.dtype)],
        grid=_grid((w, h, n), _TILE_PIXELS),
        threadgroup=_TILE_PIXELS,
        output_shapes=[(n, h, w, c + 1)],
        output_dtypes=[mx.float32],
        init_value=0,
    )[0]


def _combine(co: mx.array, fl: mx.array, mask: mx.array, imgs: mx.array, c0: int) -> tuple[mx.array, mx.array]:
    """`_COMBINE` of the rows `[c0, c0 + nr)`: the nine-channel warps (dtype of `co`) and their mean (float32)."""
    b, nr, w, _ = co.shape
    iw, mean = _COMBINE(
        inputs=[co, fl, mask, imgs, mx.array([b, nr, w, imgs.shape[1], c0, 0, 0, 0], dtype=mx.int32)],
        template=[("T", co.dtype)],
        grid=_grid((w, nr, b), _TILE_PIXELS),
        threadgroup=_TILE_PIXELS,
        output_shapes=[(b, nr, w, 9), (b, nr, w, 3)],
        output_dtypes=[co.dtype, mx.float32],
    )
    return iw, mean


# elementwise ------------------------------------------------------------------------------------------------------


@partial(mx.compile, shapeless=True)
def _bias_relu(x: mx.array, b: mx.array) -> mx.array:
    return mx.maximum(x + b, 0)


@partial(mx.compile, shapeless=True)
def _bias_lrelu(x: mx.array, b: mx.array) -> mx.array:
    y = x + b
    return mx.maximum(y, 0.1 * y)


@partial(mx.compile, shapeless=True)
def _bias_prelu(x: mx.array, b: mx.array, a: mx.array) -> mx.array:
    y = x + b
    return mx.maximum(y, 0) + a * mx.minimum(y, 0)


@partial(mx.compile, shapeless=True)
def _add_bias(x: mx.array, b: mx.array, s: mx.array) -> mx.array:
    return x + b + s


@partial(mx.compile, shapeless=True)
def _add_bias_lrelu(x: mx.array, b: mx.array, s: mx.array) -> mx.array:
    y = x + b + s
    return mx.maximum(y, 0.1 * y)


@partial(mx.compile, shapeless=True)
def _add_bias_prelu(x: mx.array, b: mx.array, s: mx.array, a: mx.array) -> mx.array:
    y = x + b + s
    return mx.maximum(y, 0) + a * mx.minimum(y, 0)


def _instance_norm(x: mx.array) -> mx.array:
    """`InstanceNorm2d` (no affine, eps 1e-5) of one NHWC image: float32 statistics, a multiply-add in its dtype."""
    mean, var = ops.channel_stats(x.reshape(-1, x.shape[-1]))
    scale = mx.rsqrt(var + 1e-5)
    return x * scale.astype(x.dtype) - (mean * scale).astype(x.dtype)


def _halve(x: mx.array) -> mx.array:
    """`F.avg_pool2d(x, 2, 2)` of an NHWC map (an odd last row / column dropped), in float32."""
    n, h, w, c = x.shape
    h, w = h // 2, w // 2
    return 0.25 * x[:, : 2 * h, : 2 * w].astype(mx.float32).reshape(n, h, 2, w, 2, c).sum(axis=(2, 4))


def _reflect(x: mx.array) -> mx.array:
    """`F.pad(x, (1, 1, 1, 1), mode="reflect")` of an NHWC map."""
    x = mx.concatenate([x[:, 1:2], x, x[:, -2:-1]], axis=1)
    return mx.concatenate([x[:, :, 1:2], x, x[:, :, -2:-1]], axis=2)


def _blur(x: mx.array) -> mx.array:
    """The splatting weights' 3 x 3 Gaussian (1 2 1 / 2 4 2 / 1 2 1 over 16) with reflected edges."""
    for axis in (1, 2):
        lo = (slice(None),) * axis
        pad = mx.concatenate([x[(*lo, slice(1, 2))], x, x[(*lo, slice(-2, -1))]], axis=axis)
        n = x.shape[axis]
        x = 0.25 * pad[(*lo, slice(0, n))] + 0.5 * pad[(*lo, slice(1, n + 1))] + 0.25 * pad[(*lo, slice(2, n + 2))]
    return x


def _shuffle(x: mx.array) -> mx.array:
    """`nn.PixelShuffle(2)` of an NHWC map."""
    n, h, w, c = x.shape
    return x.reshape(n, h, w, c // 4, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(n, 2 * h, 2 * w, c // 4)


def _shuffle2(x: mx.array) -> mx.array:
    """Two `nn.PixelShuffle(2)` in a row of an NHWC map."""
    n, h, w, c = x.shape
    return x.reshape(n, h, w, c // 16, 2, 2, 2, 2).transpose(0, 1, 6, 4, 2, 7, 5, 3).reshape(n, 4 * h, 4 * w, c // 16)


def _grid_xy(h: int, w: int) -> mx.array:
    """`coords_grid` as `[1, 2, h, w]` (x, y) float32."""
    return mx.stack(
        [mx.broadcast_to(mx.arange(w, dtype=mx.float32)[None], (h, w)),
         mx.broadcast_to(mx.arange(h, dtype=mx.float32)[:, None], (h, w))],
    )[None]  # fmt: skip


def _bilinear(x: mx.array, ratio: float, size: tuple[int, int]) -> mx.array:
    return ops.bilinear_nhwc(x, size, (ratio, ratio), align=False)


class Net:
    """The MLX network: the converted weights and the stages of one call."""

    def __init__(self, p: dict[str, mx.array], dtype: str, iters: int, *, band: int = _BAND) -> None:
        """Hold `prepare`'s output `p` (in `dtype`, the keepers of `fp32` in float32); RAFT runs `iters` updates."""
        self.dtype = getattr(mx, dtype)
        self.iters = iters
        self.band = band
        self.p = {k: v if fp32(k) or v.dtype == self.dtype else v.astype(self.dtype) for k, v in p.items()}
        mx.eval(self.p)
        self._wide = {n: conv_ops.weights(self.p[f"{n}.w"], 4, self.dtype) for n in _WIDE}
        self._step = mx.compile(self._iteration)

    # layers -----------------------------------------------------------------------------------------------------------

    def _c(self, x: mx.array, name: str, stride: int = 1) -> mx.array:
        """A convolution (`same` padding of its odd kernel) or 1 x 1 matrix product, without the bias."""
        if name in self._wide:
            return conv_ops.conv3x3(x, self._wide[name])
        w = self.p[f"{name}.w"]
        if w.ndim == 2:  # noqa: PLR2004 - a 1 x 1 convolution's `[I, O]`
            return (x[:, ::stride, ::stride] if stride > 1 else x) @ w
        return mx.conv2d(x, w, stride, (w.shape[1] // 2, w.shape[2] // 2))

    def _cb(self, x: mx.array, name: str, stride: int = 1) -> mx.array:
        return self._c(x, name, stride) + self.p[f"{name}.b"]

    def _lrelu(self, x: mx.array, name: str) -> mx.array:
        return _bias_lrelu(self._c(x, name), self.p[f"{name}.b"])

    def _prelu(self, x: mx.array, name: str) -> mx.array:
        if name in self._wide:  # the bias and the PReLU in the convolution's output pass
            b, a = self.p[f"{name}.b"], self.p[f"{name}.a"]
            return conv_ops.conv3x3(x, self._wide[name], b, act=2, slope=a)
        return _bias_prelu(self._c(x, name), self.p[f"{name}.b"], self.p[f"{name}.a"])

    def _lateral(self, x: mx.array, name: str, *, last: bool = False) -> mx.array:
        """`LateralBlock`: `x + conv(lrelu(conv(x)))` (the leaky ReLU after it fused when `last`)."""
        y = self._c(self._lrelu(x, f"{name}.a"), f"{name}.b")
        add = _add_bias_lrelu if last else _add_bias
        return add(y, self.p[f"{name}.b.b"], x)

    def _resblock(self, x: mx.array, name: str) -> mx.array:
        """`ResBlock`: the last `side` channels of the first two convolutions' outputs go through a convolution each."""
        s = self.p[f"{name}.c2.w"].shape[0]
        out = self._prelu(x, f"{name}.c1")
        out = mx.concatenate([out[..., :-s], self._prelu(out[..., -s:], f"{name}.c2")], axis=-1)
        mx.eval(out)  # a command buffer keeps its temporaries until it ends: a few layers at a time bound the peak
        out = self._prelu(out, f"{name}.c3")
        out = mx.concatenate([out[..., :-s], self._prelu(out[..., -s:], f"{name}.c4")], axis=-1)
        mx.eval(out)
        return _add_bias_prelu(self._c(out, f"{name}.c5"), self.p[f"{name}.c5.b"], x, self.p[f"{name}.p"])

    # encoders ---------------------------------------------------------------------------------------------------------

    def _fnet(self, x: mx.array) -> mx.array:
        """The feature encoder of one image `[1, H, W, 3]` -> `[1, H / 8, W / 8, 256]`."""
        x = mx.maximum(_instance_norm(self._c(x, "f.s", 2)), 0)
        for li in (1, 2, 3):
            for j in (0, 1):
                n = f"f.{li}{j}"
                stride = 2 if li > 1 and j == 0 else 1
                y = mx.maximum(_instance_norm(self._c(x, f"{n}.c1", stride)), 0)
                y = mx.maximum(_instance_norm(self._c(y, f"{n}.c2")), 0)
                d = _instance_norm(self._c(x, f"{n}.d", stride)) if f"{n}.d.w" in self.p else x
                x = mx.maximum(d + y, 0)
                mx.eval(x)
        return self._cb(x, "f.o")

    def _cnet(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """The context encoder (folded batch norms) of a batch: its output and the features of layers 2 and 3."""
        x = _bias_relu(self._c(x, "c.s", 2), self.p["c.s.b"])
        feats = []
        for li in (1, 2, 3):
            for j in (0, 1):
                n = f"c.{li}{j}"
                stride = 2 if li > 1 and j == 0 else 1
                y = _bias_relu(self._c(x, f"{n}.c1", stride), self.p[f"{n}.c1.b"])
                y = _bias_relu(self._c(y, f"{n}.c2"), self.p[f"{n}.c2.b"])
                d = self._cb(x, f"{n}.d", stride) if f"{n}.d.w" in self.p else x
                x = mx.maximum(d + y, 0)
                mx.eval(x)
            feats.append(x)
        return self._cb(x, "c.o"), feats[1], feats[2]

    # RAFT -------------------------------------------------------------------------------------------------------------

    def _iteration(
        self, hidden: mx.array, flow: mx.array, shares: list[mx.array], queries: mx.array, *levels: mx.array
    ) -> tuple[mx.array, mx.array]:
        """One update: the correlation windows at the flow, the motion features, two GRU passes, the flow delta."""
        p, dt = self.p, self.dtype
        _, h, w, _ = flow.shape
        coords = _grid_xy(h, w) + flow.transpose(0, 3, 1, 2)
        corr = ops.corr_windows(queries, list(levels), coords, _RADIUS, 1 / math.sqrt(queries.shape[-1]))
        corr = corr.transpose(0, 2, 3, 1).astype(dt)
        cor = _bias_relu(corr @ p["ub.c1.w"], p["ub.c1.b"])
        cor = _bias_relu(self._c(cor, "ub.c2"), p["ub.c2.b"])
        flo = _bias_relu(self._c(flow, "ub.f1"), p["ub.f1.b"]).astype(dt)
        flo = _bias_relu(self._c(flo, "ub.f2"), p["ub.f2.b"])
        m = _bias_relu(self._c(mx.concatenate([cor, flo], axis=-1), "ub.m"), p["ub.m.b"])
        motion = mx.concatenate([m[..., :126], flow.astype(dt)], axis=-1)
        c = hidden.shape[-1]
        for i, share in enumerate(shares, 1):
            pad = (0, 2) if i == 1 else (2, 0)
            zr = mx.sigmoid(mx.conv2d(mx.concatenate([hidden, motion], axis=-1), p[f"ub.g{i}.zr"], padding=pad)
                            + share[..., : 2 * c])  # fmt: skip
            z, r = zr[..., :c], zr[..., c:]
            q = mx.tanh(mx.conv2d(mx.concatenate([r * hidden, motion], axis=-1), p[f"ub.g{i}.q"], padding=pad)
                        + share[..., 2 * c :])  # fmt: skip
            hidden = (1 - z) * hidden + z * q
        y = _bias_relu(self._c(hidden, "ub.fh1"), p["ub.fh1.b"])
        return hidden, flow + self._cb(y, "ub.fh2").astype(mx.float32)

    def _flows(self, ctx: mx.array, fnet: mx.array) -> mx.array:
        """RAFT's flows of both directions (rows `[:B]`: 1 -> 2, `[B:]`: 2 -> 1), full size, `[2B, H, W, 2]` float32."""
        p, dt = self.p, self.dtype
        n, h, w, _ = fnet.shape
        b = n // 2
        levels = [mx.concatenate([fnet[b:], fnet[:b]])]
        for _ in range(_LEVELS - 1):
            levels.append(_halve(levels[-1]).astype(dt))
        hidden, inp = mx.tanh(ctx[..., :128]), mx.maximum(ctx[..., 128:], 0)
        shares = [
            mx.conv2d(inp, p[f"ub.g{i}.ctx.w"], padding=(0, 2) if i == 1 else (2, 0)) + p[f"ub.g{i}.ctx.b"]
            for i in (1, 2)
        ]
        flow = mx.zeros((n, h, w, 2), mx.float32)
        mx.eval(levels, hidden, shares)
        for _ in range(self.iters):
            hidden, flow = self._step(hidden, flow, shares, fnet, *levels)
            mx.eval(hidden, flow)
        del levels, shares, inp
        mask = _bias_relu(self._c(hidden, "ub.mk1"), p["ub.mk1.b"]) @ p["ub.mk2.w"] + p["ub.mk2.b"]
        mask = mx.softmax(mask.astype(mx.float32).reshape(n, h, w, 9, 8, 8), axis=3)
        fp = mx.pad(8 * flow, [(0, 0), (1, 1), (1, 1), (0, 0)])
        near = mx.stack([fp[:, i : i + h, j : j + w] for i in range(3) for j in range(3)], axis=3)  # [n, h, w, 9, 2]
        up = (mask[..., None] * near[:, :, :, :, None, None, :]).sum(axis=3)  # [n, h, w, 8, 8, 2]
        up = up.transpose(0, 1, 3, 2, 4, 5).reshape(n, 8 * h, 8 * w, 2)
        mx.eval(up)
        return up

    # the flow at time t -----------------------------------------------------------------------------------------------

    def _weights(self, flows: mx.array) -> mx.array:
        """`cal_splatting_weights`: `[2B, H, W, 1]` (rows `[:B]` for flow 1 -> 2, `[B:]` for 2 -> 1), float32."""
        b = flows.shape[0] // 2
        sq = _blur(mx.concatenate([flows * flows, flows], axis=-1))
        var = mx.mean(mx.sqrt(mx.maximum(sq[..., :2] - sq[..., 2:] * sq[..., 2:], 1e-9)), axis=-1, keepdims=True)
        err = mx.mean(mx.abs(-_warp(flows, flows, shift=b) - flows), axis=-1, keepdims=True)
        alpha = self.p["alpha"]
        return 1 / (1 + err * alpha[1]) + 1 / (1 + var * alpha[0])

    def _encode(self, x: mx.array, name: str, laterals: int) -> mx.array:
        """`cnn_encoder` / `res_conv`: two convs, a leaky ReLU, lateral blocks, a leaky ReLU, a reflect-padded conv."""
        x = self._cb(self._cb(x, f"{name}.0"), f"{name}.1")
        x = mx.maximum(x, 0.1 * x)
        for i in range(laterals):
            x = self._lateral(x, f"{name}.l{i}", last=i == laterals - 1)
        return self._reflect_conv(x, f"{name}.o")

    def _reflect_conv(self, x: mx.array, name: str) -> mx.array:
        return mx.conv2d(_reflect(x), self.p[f"{name}.w"]) + self.p[f"{name}.b"]

    def _hyponet(self, lat: mx.array, t: float) -> mx.array:
        """The SIREN on (t, y, x) and the latent `[B, H, W, 32]` -> `[B, H, W, 2]` (float32, in row chunks)."""
        p = self.p
        b, h, w, _ = lat.shape
        xs = (0.5 + mx.arange(w, dtype=mx.float32)) / w * 2 - 1
        ys = (0.5 + mx.arange(h, dtype=mx.float32)) / h * 2 - 1
        rows = max(1, _HYPO // (b * w))
        outs = []
        for r0 in range(0, h, rows):
            r1 = min(h, r0 + rows)
            coord = mx.stack(
                [mx.full((r1 - r0, w), t, dtype=mx.float32), mx.broadcast_to(ys[r0:r1, None], (r1 - r0, w)),
                 mx.broadcast_to(xs[None], (r1 - r0, w))], axis=-1,
            )  # fmt: skip
            x = mx.concatenate([lat[:, r0:r1], mx.broadcast_to(coord, (b, r1 - r0, w, 3))], axis=-1)
            for i in range(5):
                x = x @ p[f"hy.w{i}"] + p[f"hy.b{i}"]
                if i < 4:  # noqa: PLR2004
                    x = mx.sin(x)
            outs.append(x + p["hy.ob"])
            mx.eval(outs[-1])
        return mx.concatenate(outs, axis=1)

    def _flow_t(self, flows: mx.array, t: float) -> mx.array:
        """The flow at time t (`GIMMVFI_R.predict_flow` and the unnormalising): `[B, H, W, 2]` float32."""
        b = flows.shape[0] // 2
        scaler = mx.max(mx.abs(flows).reshape(2, b, -1), axis=(0, 2)).reshape(b, 1, 1, 1)  # [B, 1, 1, 1]
        sign = mx.array([1.0] * b + [-1.0] * b).reshape(-1, 1, 1, 1)
        normal = (flows * sign / mx.concatenate([scaler, scaler]) + 1.0) / 2.0
        weights = self._weights(flows)
        lat = self._encode(normal.astype(self.dtype), "ce", 3)  # [2B, H, W, 16]
        del normal
        mx.eval(lat, weights)
        fl = mx.concatenate([flows[:b] * t, flows[b:] * (1.0 - t)])
        acc = _splat(lat, weights, fl)
        del fl, weights
        den = acc[..., 16:]
        s = acc[..., :16] / mx.where(den == 0, 1.0, den)  # [2B, H, W, 16] float32
        del acc, den
        sp = mx.concatenate([s[:b], s[b:]], axis=-1)  # [B, H, W, 32]
        x = mx.concatenate([lat[:b], lat[b:], sp.astype(self.dtype)], axis=-1)
        del lat, s
        res = self._encode(x, "rc", 1)
        del x
        latent = sp + res.astype(mx.float32)
        del sp, res
        mx.eval(latent)
        out = self._hyponet(latent, t)
        del latent
        return (out * 2.0 - 1.0) * scaler

    # the frame --------------------------------------------------------------------------------------------------------

    def _upsampler(self, x: mx.array, name: str) -> mx.array:
        """The decoders' `upsample` after its pixel shuffles: five convolutions, a 1 x 1 convolution, a ReLU."""
        for i in range(5):
            x = self._prelu(x, f"{name}.u{i}")
        return mx.maximum(self._cb(x, f"{name}.uo"), 0)

    def _convblock(self, x: mx.array, name: str) -> mx.array:
        x = self._prelu(x, f"{name}.k0")
        for i in range(3):
            mx.eval(x)
            x = self._resblock(x, f"{name}.r{i}")
        return self._cb(x, f"{name}.k4")

    def _init_decoder(self, feat: mx.array, imgs: mx.array, inr: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """`NewInitDecoder`: flows `[B, h/4, w/4, 2]` (from both frames' inputs `inr`, `[2B, ...]`), mask, features."""
        dt = self.dtype
        b = feat.shape[0] // 2
        h4, w4 = inr.shape[1:3]
        f = _warp(self._upsampler(_shuffle(feat), "id"), inr)
        small = _bilinear(imgs, 4.0, (h4, w4))
        wi = _warp(small, inr)
        parts = [f[:b], f[b:], inr[:b], inr[b:], small[:b], small[b:], wi[:b], wi[b:]]
        out = self._convblock(mx.concatenate([a.astype(dt) for a in parts], axis=-1), "id")
        return (
            inr[:b] + out[..., 0:2].astype(mx.float32),
            inr[b:] + out[..., 2:4].astype(mx.float32),
            out[..., 4:133],
        )

    def _update(self, name: str, net: mx.array, flow: mx.array, cor: mx.array) -> tuple[mx.array, mx.array]:
        """AMT's `BasicUpdateBlock` without its resizing: `cor` is `convc1`'s output (before the bias)."""
        p, dt = self.p, self.dtype
        cor = _bias_lrelu(cor, p[f"{name}.c1.b"])
        cor = self._lrelu(cor, f"{name}.c2")
        flo = _bias_lrelu(self._c(flow, f"{name}.f1"), p[f"{name}.f1.b"]).astype(dt)
        flo = self._lrelu(flo, f"{name}.f2")
        inp = _bias_lrelu(self._c(mx.concatenate([cor, flo], axis=-1), f"{name}.cv"), p[f"{name}.cv.b"])
        inp = mx.concatenate([inp[..., :188], flow.astype(dt), net], axis=-1)
        out = self._cb(self._lrelu(inp, f"{name}.g1"), f"{name}.g2")
        hid = _bias_lrelu(self._c(out, f"{name}.h"), p[f"{name}.h.b"])
        return self._cb(hid[..., :192], f"{name}.fe"), self._cb(hid[..., 192:], f"{name}.fl")

    def _updates(
        self, qp: mx.array, bp: mx.array, ft: mx.array, fls: tuple[mx.array, mx.array], t: float
    ) -> tuple[mx.array, mx.array, mx.array]:
        """`amt_update4_low` (at 1/8, on the correlation lookup) and `amt_update4_high` (at 1/4)."""
        dt = self.dtype
        fl0, fl1 = fls
        b, h4, w4, _ = ft.shape
        h8, w8 = h4 // 2, w4 // 2
        ds0, ds1 = 0.5 * _bilinear(fl0, 2.0, (h8, w8)), 0.5 * _bilinear(fl1, 2.0, (h8, w8))
        coords = mx.concatenate([ds1 / (1.0 - t), ds0 / t]).transpose(0, 3, 1, 2) + _grid_xy(h8, w8)
        levels = [bp]
        for _ in range(_LEVELS - 1):
            levels.append(_halve(levels[-1]).astype(dt))
        corr = ops.corr_windows(qp, levels, coords, _RADIUS, 1 / math.sqrt(qp.shape[-1]))  # [2B, 324, h8, w8]
        corr = mx.concatenate([corr[:b], corr[b:]], axis=1).transpose(0, 2, 3, 1).astype(dt)  # [B, h8, w8, 648]
        del levels, coords
        flow = mx.concatenate([ds0, ds1], axis=-1)
        dn, df = self._update("ul", _bilinear(ft, 2.0, (h8, w8)), flow, corr @ self.p["ul.c1.w"])
        up = lambda a: ops.bilinear_nhwc(a, (h4, w4), (0.5, 0.5), align=False)  # noqa: E731
        df = 2.0 * up(df.astype(mx.float32))
        fl0, fl1 = fl0 + df[..., :2], fl1 + df[..., 2:]
        ft = ft + up(dn)
        cor = up(corr @ self.p["uh.c1.w"])  # the 1 x 1 convolution commutes with the bilinear resize
        dn, df = self._update("uh", ft, mx.concatenate([fl0, fl1], axis=-1), cor)
        df = df.astype(mx.float32)
        return fl0 + df[..., :2], fl1 + df[..., 2:], ft + dn

    def _band_rows(self, h: int, w: int) -> list[tuple[int, int]]:
        """The row bands `[y0, y1)` of the full-size decoder's output."""
        halo = _CONV_HALO + _COMB_HALO
        rows = max(self.band // w, halo)
        if h <= rows + 2 * halo:
            return [(0, h)]
        return [(y0, min(y0 + rows, h)) for y0 in range(0, h, rows)]

    def _final(  # noqa: PLR0913, PLR0917 - the 1/4 stage's results and the frames
        self, ft: mx.array, fl0: mx.array, fl1: mx.array, mask: mx.array, feat: mx.array, imgs: mx.array
    ) -> mx.array:
        """`NewMultiFlowDecoder` and `multi_flow_combine`: the frame `[B, H, W, 3]` (float32) in row bands."""
        dt = self.dtype
        b, _, _, _ = ft.shape
        h, w = imgs.shape[1:3]
        up = self._upsampler(_shuffle2(feat), "fd")  # [2B, H, W, 64]
        flows = mx.concatenate([fl0, fl1])
        mask = mask.astype(mx.float32)
        mx.eval(up)
        zeros = mx.zeros((b, 1, w, _STACK_PAD - 273), dt)
        out = []
        for y0, y1 in self._band_rows(h, w):
            c, d = max(y0 - _COMB_HALO, 0), min(y1 + _COMB_HALO, h)
            a, e = max(c - _CONV_HALO, 0), min(d + _CONV_HALO, h)
            fb = 4.0 * _resize_rows(flows, 4, a, e)  # [2B, e - a, W, 2]
            mk = _resize_rows(mask, 4, a, e)
            fw = _warp(up, fb, oy0=a)
            wi = _warp(imgs, fb, oy0=a)
            parts = [
                _resize_rows(ft, 4, a, e), fw[:b], fw[b:], fb[:b], fb[b:], mk,
                imgs[:b, a:e], imgs[b:, a:e], wi[:b], wi[b:],
            ]  # fmt: skip
            x = mx.concatenate(
                [q.astype(dt) for q in parts] + [mx.broadcast_to(zeros, (b, e - a, w, zeros.shape[-1]))], axis=-1
            )
            del fw, wi, parts
            co = self._convblock(x, "fd")[:, c - a : d - a]
            del x
            iw, mean = _combine(co, fb[:, c - a : d - a], mk[:, c - a : d - a], imgs, c)
            del co, fb, mk
            r = self._cb(
                _bias_prelu(mx.conv2d(iw, self.p["cb.1.w"], padding=3), self.p["cb.1.b"], self.p["cb.a"]), "cb.2"
            )
            r0 = y0 - c
            frame = mx.clip((mean[:, r0 : r0 + y1 - y0] + r[:, r0 : r0 + y1 - y0].astype(mx.float32) + 1.0) / 2.0, 0, 1)
            mx.eval(frame)
            out.append(frame)
        return out[0] if len(out) == 1 else mx.concatenate(out, axis=1)

    def _forward(self, image1: mx.array, image2: mx.array, t: float) -> mx.array:
        """Both frames `[B, h, w, 3]` float32 in `[0, 1]` -> the frame `[B, 3, h, w]`, float32, clamped to `[0, 1]`."""
        dt = self.dtype
        b = image1.shape[0]
        frames = mx.concatenate([image1, image2])
        rin = (2.0 * frames - 1.0).astype(dt)
        fnet = mx.concatenate([self._fnet(rin[i : i + 1]) for i in range(2 * b)])
        ctx, f2, f3 = self._cnet(rin)
        del rin
        mx.eval(fnet, ctx, f2, f3)
        flows = self._flows(ctx, fnet)
        del ctx
        qp = self._cb(fnet, "pf")
        bp = mx.concatenate([qp[b:], qp[:b]])
        feat2, feat3 = self._cb(f2, "pj2"), self._cb(f3, "pj3")
        del fnet, f2, f3
        mx.eval(qp, bp, feat2, feat3)
        flow_t = self._flow_t(flows, t)
        del flows
        imgs = 2.0 * frames - 1.0  # [2B, H, W, 3]
        h4, w4 = imgs.shape[1] // 4, imgs.shape[2] // 4
        inr = 0.25 * _bilinear(mx.concatenate([flow_t * -t, flow_t * (1.0 - t)]), 4.0, (h4, w4))
        del flow_t
        fl0, fl1, init = self._init_decoder(feat3, imgs, inr)
        mask, ft = init[..., :1], init[..., 1:]
        del feat3, init
        mx.eval(fl0, fl1, mask, ft)
        fl0, fl1, ft = self._updates(qp, bp, ft, (fl0, fl1), t)
        del qp, bp
        mx.eval(fl0, fl1, ft)
        frame = self._final(ft, fl0, fl1, mask, feat2, imgs)
        return frame.transpose(0, 3, 1, 2)

    def __call__(self, image1: np.ndarray, image2: np.ndarray, timestep: float) -> np.ndarray:
        """The frame at `timestep` of padded frames `[B, 3, H, W]` (float32 arrays), `[B, 3, H, W]` float32."""
        frames = [mx.array(im).transpose(0, 2, 3, 1) for im in (image1, image2)]
        out = self._forward(*frames, float(timestep)).astype(mx.float32)
        mx.eval(out)
        return np.array(out)
