"""FILM on Apple MLX, written in `mlx.core` operations: two frames and a time -> the frame (`Net`).

`model._interpolate` (the authors' `Interpolator.forward` with both frames in one batch), channels last, evaluated one
stage at a time so that the multi-scale intermediates never meet:

- the image pyramid, then the cascaded feature pyramid (one sub-tree extractor shared by every level: each image level
  is evaluated on its own and only the sub-levels a later level still needs are kept);
- the residual flow pyramid of both directions, coarse to fine (one predictor for the coarse levels, one per finest
  level), the first convolution split by input (`conv(cat(f, w)) = conv_f(f) + conv_w(w)`: no concatenated copy), the
  other frame's features warped by one Metal kernel (`_WARP`, bilinear, border, pixel + flow);
- the decoder: each level's input is written by one kernel (`_STACK`: both frames' features, the upsampled map, both
  frames' images and the flows, warped to the time as it writes), so that the warped pyramid is never stored. The
  decoder's `nearest 2x -> zero pad -> 2 x 2 conv` is a 2 x 2 convolution of the coarse map with four times the
  outputs (output pixel `(2p + i, 2q + j)` reads the coarse rows `p, p + 1` through the kernel rows `M_i @ W`), whose
  phases `_STACK` reads at the fine pixel.

The flows and the warps are float32, the features and convolutions the runner's dtype (as `model.Portable`).
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import metal_kernel, mx, to_mx, to_torch

if TYPE_CHECKING:
    import torch

__all__ = ["LAYOUT", "Net", "prepare"]

LAYOUT = "v1"  # version of `prepare`'s parameter layout (for the conversion cache's file name)

_TAIL = 16  # zero-padded channels after the warped features and the upsampled map: images 6, flows 4, zeros 6
_SLOPE = 0.2  # LeakyReLU


def _np(t: Any) -> np.ndarray:  # noqa: ANN401 - a torch tensor
    return t.detach().float().numpy()


def _conv(p: dict[str, np.ndarray], name: str, conv: Any, w: np.ndarray | None = None) -> None:  # noqa: ANN401 - torch
    """A `Conv2d`'s weight `[O, kh, kw, I]` (or `w`, `[O, I, kh, kw]`) and bias."""
    p[f"{name}.w"] = np.ascontiguousarray((_np(conv.weight) if w is None else w).transpose(0, 2, 3, 1))
    p[f"{name}.b"] = _np(conv.bias)


def _phases(w: np.ndarray) -> np.ndarray:
    """A 2 x 2 convolution on a nearest 2x upsampling as a convolution of the coarse map.

    The weight `[O, I, 2, 2]` is applied to the upsampling zero padded right and bottom; here `[4 * O, I, 2, 2]`, output
    channel `(2 i + j) * O + o` for the fine pixel `(2p + i, 2q + j)`.
    """
    m = np.array([[[1.0, 1.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]], np.float32)  # [phase, kernel row, tap]
    return np.einsum("ira,jsb,ocab->ijocrs", m, m, w).reshape(-1, w.shape[1], 2, 2)


def _stacked(w: np.ndarray, f: int, up: int) -> np.ndarray:
    """A decoder conv's weight `[O, I, kh, kw]` with its inputs in `_STACK`'s order.

    Upstream's: image 1 (3), features 1 (`f`), image 2 (3), features 2 (`f`), the two flows (2 each), then the `up`
    upsampled channels. Here: features 1, features 2, the upsampled map, images 1, 2, the flows and `_TAIL - 10` zeros.
    """
    p = w[:, : 2 * f + 10]
    img1, feat1, img2 = p[:, :3], p[:, 3 : 3 + f], p[:, 3 + f : 6 + f]
    feat2, flows = p[:, 6 + f : 6 + 2 * f], p[:, 6 + 2 * f :]
    zeros = np.zeros((w.shape[0], _TAIL - 10, *w.shape[2:]), w.dtype)
    return np.concatenate([feat1, feat2, w[:, 2 * f + 10 : 2 * f + 10 + up], img1, img2, flows, zeros], 1)


def prepare(net: Any) -> dict[str, mx.array]:  # noqa: ANN401 - `net.Interpolator`, eval, float32, on the CPU
    """The float32 parameters of the MLX network, from the PyTorch one (channels last)."""
    p: dict[str, np.ndarray] = {}
    for k, level in enumerate(net.extract.extract_sublevels.convs):
        for j in range(2):
            _conv(p, f"x{k}.{j}", level[j][0])
    own = net.predict_flow._predictors  # noqa: SLF001 - coarse to fine: levels 2, 1, 0
    heads = [("s", net.predict_flow._predictor), *((f"o{len(own) - 1 - k}", h) for k, h in enumerate(own))]  # noqa: SLF001
    for name, head in heads:
        convs = [c[0] for c in head._convs]  # noqa: SLF001
        first = _np(convs[0].weight)
        c = first.shape[1] // 2
        p[f"f{name}.0f.w"] = np.ascontiguousarray(first[:, :c].transpose(0, 2, 3, 1))  # own features
        p[f"f{name}.0w.w"] = np.ascontiguousarray(first[:, c:].transpose(0, 2, 3, 1))  # the other frame's, warped
        p[f"f{name}.0.b"] = _np(convs[0].bias)
        for k, conv in enumerate(convs[1:], 1):
            _conv(p, f"f{name}.{k}", conv)
    fuse = net.fuse
    for k, level in enumerate(fuse.convs):  # coarse to fine
        up, merge, refine = (c[0] for c in level)
        up_w, merge_w = _np(up.weight), _np(merge.weight)
        f = (merge_w.shape[1] - up.out_channels - 10) // 2
        if k == 0:  # the coarsest level's stacked input is the first convolution's input
            up_w = _stacked(up_w, (up_w.shape[1] - 10) // 2, 0)
        _conv(p, f"u{k}", up, _phases(up_w))
        p[f"u{k}.b"] = np.tile(_np(up.bias), 4)
        _conv(p, f"m{k}", merge, _stacked(merge_w, f, up.out_channels))
        _conv(p, f"r{k}", refine)
    _conv(p, "out", fuse.output_conv)
    return {k: mx.array(v) for k, v in p.items()}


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

# One thread: 4 channels of one pixel (the channel group is the fastest grid axis, so a warp reads contiguous runs).
_WARP = metal_kernel(
    name="film_warp",
    input_names=["x", "fl", "d"],
    output_names=["out"],
    header=_HEADER,
    source="""
        // sample n of `out` = sample (n + N / 2) % N of `x` read at the flow `fl` of sample n
        const int N = d[0], h = d[1], w = d[2], C = d[3];
        int g = thread_position_in_grid.x, ox = thread_position_in_grid.y, z = thread_position_in_grid.z;
        int n = z % N, oy = z / N;
        if (4 * g >= C || ox >= w || oy >= h) return;
        size_t at = (size_t(n) * h + oy) * w + ox;
        Tap t = tap(fl[2 * at], fl[2 * at + 1], ox, oy, h, w);
        const device T* base = x + size_t((n + N / 2) % N) * h * w * C;
        float4 p00 = float4(vec<T, 4>(((const device packed_vec<T, 4>*)(base + size_t(t.o00) * C))[g]));
        float4 p01 = float4(vec<T, 4>(((const device packed_vec<T, 4>*)(base + size_t(t.o01) * C))[g]));
        float4 p10 = float4(vec<T, 4>(((const device packed_vec<T, 4>*)(base + size_t(t.o10) * C))[g]));
        float4 p11 = float4(vec<T, 4>(((const device packed_vec<T, 4>*)(base + size_t(t.o11) * C))[g]));
        float4 r = t.w00 * p00 + t.w01 * p01 + t.w10 * p10 + t.w11 * p11;
        ((device packed_vec<T, 4>*)(out + at * C))[g] = vec<T, 4>(r);
    """,
)

_STACK = metal_kernel(
    name="film_stack",
    input_names=["feat", "img", "fl", "up", "d"],
    output_names=["out"],
    header=_HEADER,
    source="""
        // pair b of a level's decoder input: frame 1's and frame 2's `F` features warped by the flows `fl` (frame 1
        // by the flow of row B + b, frame 2 by the one of row b), the `CU` upsampled channels (phase (oy & 1) * 2 +
        // (ox & 1) of the coarse pixel), both images warped, both flows, zeros up to `CO`
        const int B = d[0], h = d[1], w = d[2], F = d[3], CU = d[4], CO = d[5];
        int g = thread_position_in_grid.x, ox = thread_position_in_grid.y, z = thread_position_in_grid.z;
        int b = z % B, oy = z / B;
        if (4 * g >= CO || ox >= w || oy >= h) return;
        size_t sf = size_t(h) * w, px = size_t(oy) * w + ox;
        device packed_vec<T, 4>* o = (device packed_vec<T, 4>*)(out + (size_t(b) * sf + px) * CO) + g;
        const int gf = F / 4, gu = CU / 4;
        if (g < 2 * gf) {
            int s = g >= gf, gc = g - s * gf;
            size_t fo = size_t(s ? b : b + B) * sf + px;
            Tap t = tap(fl[2 * fo], fl[2 * fo + 1], ox, oy, h, w);
            const device T* base = feat + size_t(b + s * B) * sf * F;
            float4 p00 = float4(vec<T, 4>(((const device packed_vec<T, 4>*)(base + size_t(t.o00) * F))[gc]));
            float4 p01 = float4(vec<T, 4>(((const device packed_vec<T, 4>*)(base + size_t(t.o01) * F))[gc]));
            float4 p10 = float4(vec<T, 4>(((const device packed_vec<T, 4>*)(base + size_t(t.o10) * F))[gc]));
            float4 p11 = float4(vec<T, 4>(((const device packed_vec<T, 4>*)(base + size_t(t.o11) * F))[gc]));
            o[0] = vec<T, 4>(t.w00 * p00 + t.w01 * p01 + t.w10 * p10 + t.w11 * p11);
        } else if (g < 2 * gf + gu) {
            int ph = (oy & 1) * 2 + (ox & 1);
            const device T* p = up + ((size_t(b) * (h / 2) + (oy >> 1)) * (w / 2) + (ox >> 1)) * 4 * CU + ph * CU;
            o[0] = ((const device packed_vec<T, 4>*)p)[g - 2 * gf];
        } else {
            size_t f1 = size_t(b + B) * sf + px, f2 = size_t(b) * sf + px;
            Tap t1 = tap(fl[2 * f1], fl[2 * f1 + 1], ox, oy, h, w), t2 = tap(fl[2 * f2], fl[2 * f2 + 1], ox, oy, h, w);
            float v[4];
            for (int k = 0; k < 4; ++k) {
                int c = 4 * (g - 2 * gf - gu) + k;
                v[k] = 0.0f;
                if (c < 6) {
                    int s = c / 3, ch = c % 3;
                    const device T* base = img + size_t(b + s * B) * sf * 3 + ch;
                    Tap t = s ? t2 : t1;
                    v[k] = t.w00 * float(base[t.o00 * 3]) + t.w01 * float(base[t.o01 * 3])
                        + t.w10 * float(base[t.o10 * 3]) + t.w11 * float(base[t.o11 * 3]);
                } else if (c < 8) {
                    v[k] = fl[2 * f1 + c - 6];
                } else if (c < 10) {
                    v[k] = fl[2 * f2 + c - 8];
                }
            }
            o[0] = vec<T, 4>(v[0], v[1], v[2], v[3]);
        }
    """,
)

_TILE = (16, 4, 2)  # threads per threadgroup: channel groups, pixel columns, rows x batch
_SPARE = 8  # elements of an unused kernel input: MLX hands shorter arrays over in Metal's `constant` address space


def _grid(groups: int, w: int, rows: int) -> tuple[int, int, int]:
    return tuple(-(-n // t) * t for n, t in zip((groups, w, rows), _TILE, strict=True))  # ty: ignore[invalid-return-type]


def _warp(x: mx.array, flow: mx.array) -> mx.array:
    """`x` `[2B, h, w, C]` with sample n read from sample `(n + B) % 2B` at the flow of sample n (`[2B, h, w, 2]`)."""
    n, h, w, c = x.shape
    return _WARP(
        inputs=[x, flow, mx.array([n, h, w, c, 0, 0, 0, 0], dtype=mx.int32)],
        template=[("T", x.dtype)],
        grid=_grid(c // 4, w, h * n),
        threadgroup=_TILE,
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


def _stack(feat: mx.array, img: mx.array, flow: mx.array, up: mx.array | None) -> mx.array:
    """A level's decoder input `[B, h, w, 2F + CU + _TAIL]` of the frames `feat` / `img` `[2B, ...]` (see `_STACK`)."""
    n, h, w, f = feat.shape
    b = n // 2
    cu = 0 if up is None else up.shape[-1] // 4
    co = 2 * f + cu + _TAIL
    return _STACK(
        inputs=[
            feat,
            img,
            flow,
            mx.zeros((_SPARE,), feat.dtype) if up is None else up,
            mx.array([b, h, w, f, cu, co, 0, 0], dtype=mx.int32),
        ],
        template=[("T", feat.dtype)],
        grid=_grid(co // 4, w, h * b),
        threadgroup=_TILE,
        output_shapes=[(b, h, w, co)],
        output_dtypes=[feat.dtype],
    )[0]


@partial(mx.compile, shapeless=True)
def _bias_act(x: mx.array, b: mx.array) -> mx.array:
    y = x + b
    return mx.maximum(y, _SLOPE * y)


@partial(mx.compile, shapeless=True)
def _sum_act(x: mx.array, y: mx.array, b: mx.array) -> mx.array:
    s = x + y + b
    return mx.maximum(s, _SLOPE * s)


@partial(mx.compile, shapeless=True)
def _bias_f32(x: mx.array, b: mx.array) -> mx.array:
    return (x + b).astype(mx.float32)


@partial(mx.compile, shapeless=True)
def _pool_sum(a: mx.array, b: mx.array, c: mx.array, d: mx.array) -> mx.array:
    return (a + b + c + d) * 0.25


def _pool(x: mx.array) -> mx.array:
    """`avg_pool2d(2, 2)` of `[N, H, W, C]` (even sizes)."""
    n, h, w, c = x.shape
    x = x.reshape(n, h // 2, 2, w // 2, 2, c)
    return _pool_sum(x[:, :, 0, :, 0], x[:, :, 0, :, 1], x[:, :, 1, :, 0], x[:, :, 1, :, 1])


def _up2(x: mx.array) -> mx.array:
    """`F.interpolate(x, scale_factor=2, mode="bilinear")` (half-pixel centres, edges clamped) of `[N, h, w, C]`."""
    for axis in (1, 2):
        lo = mx.concatenate([mx.take(x, mx.array([0]), axis), mx.take(x, mx.arange(x.shape[axis] - 1), axis)], axis)
        hi = mx.concatenate(
            [mx.take(x, mx.arange(1, x.shape[axis]), axis), mx.take(x, mx.array([x.shape[axis] - 1]), axis)], axis
        )
        pair = mx.stack([0.75 * x + 0.25 * lo, 0.75 * x + 0.25 * hi], axis + 1)
        shape = list(x.shape)
        shape[axis] *= 2
        x = pair.reshape(shape)
    return x


class Net:
    """The MLX network: the converted weights and the stages of one call."""

    def __init__(self, p: dict[str, mx.array], dtype: str, *, levels: int, fusion_levels: int, sub_levels: int) -> None:
        """Hold `prepare`'s output `p` (in `dtype`).

        `levels` is the image pyramid's depth, `fusion_levels` the finest levels warped and fused, `sub_levels` the
        depth of the extractor's sub-trees.
        """
        self.dtype = getattr(mx, dtype)
        self.levels, self.fusion_levels, self.sub_levels = levels, fusion_levels, sub_levels
        self.p = {k: v.astype(self.dtype) if v.dtype != self.dtype else v for k, v in p.items()}
        self.own = sorted(int(k[2:].split(".")[0]) for k in self.p if k.startswith("fo") and k.endswith(".0.b"))
        self.convs = {}  # head -> the number of convolutions after the first one
        for head in ["s", *(f"o{i}" for i in self.own)]:
            self.convs[head] = max(
                int(k.split(".")[1]) for k in self.p if k.startswith(f"f{head}.") and k.endswith(".b")
            )
        mx.eval(self.p)

    def _conv(self, x: mx.array, name: str, *, padding: int = 1) -> mx.array:
        return mx.conv2d(x, self.p[f"{name}.w"], padding=padding)

    def _conv_act(self, x: mx.array, name: str, *, padding: int = 1) -> mx.array:
        return _bias_act(self._conv(x, name, padding=padding), self.p[f"{name}.b"])

    def _extract(self, images: list[mx.array]) -> list[mx.array]:
        """The cascaded feature pyramid: each level's sub-tree (shared weights), then each level's channels joined."""
        subs: dict[tuple[int, int], mx.array] = {}
        feats = []
        for i, image in enumerate(images):
            x = image
            n = min(len(images) - i, self.sub_levels)
            for j in range(n):
                x = self._conv_act(self._conv_act(x, f"x{j}.0"), f"x{j}.1")
                subs[i, j] = x
                if j < n - 1:
                    x = _pool(x)
            parts = [subs.pop((i - j, j)) for j in range(min(i + 1, self.sub_levels))]
            feats.append(parts[0] if len(parts) == 1 else mx.concatenate(parts, -1))
            del parts, x
            mx.eval(feats[-1], *(subs[i, j] for j in range(1, n)))
        return feats

    def _predict(self, head: str, feat: mx.array, warped: mx.array) -> mx.array:
        """`FlowEstimator.forward(f, warped)` without the `cat` (float32 `[N, h, w, 2]`)."""
        p = f"f{head}"
        net = _sum_act(self._conv(feat, f"{p}.0f"), self._conv(warped, f"{p}.0w"), self.p[f"{p}.0.b"])
        for k in range(1, self.convs[head]):
            net = self._conv_act(net, f"{p}.{k}", padding=1 if self.p[f"{p}.{k}.w"].shape[1] == 3 else 0)  # noqa: PLR2004
        return _bias_f32(self._conv(net, f"{p}.{self.convs[head]}", padding=0), self.p[f"{p}.{self.convs[head]}.b"])

    def _flows(self, feats: list[mx.array]) -> list[mx.array]:
        """The flow pyramid of both directions of the finest `fusion_levels` levels (float32; rows `[:B]`: 1 -> 2)."""
        n = feats[0].shape[0]
        top = feats[-1]
        v = self._predict("s", top, mx.concatenate([top[n // 2 :], top[: n // 2]]))
        flows: dict[int, mx.array] = {len(feats) - 1: v}
        mx.eval(v)
        for i in range(len(feats) - 2, -1, -1):
            v = _up2(2 * v)
            warped = _warp(feats[i], v)
            v = v + self._predict(f"o{i}" if i in self.own else "s", feats[i], warped)
            del warped
            mx.eval(v)
            flows[i] = v
        return [flows[i] for i in range(self.fusion_levels)]

    def _fuse(self, images: list[mx.array], feats: list[mx.array], flows: list[mx.array], t: float) -> mx.array:
        """The decoder: the frame `[B, h, w, 3]` of the pair, float32."""
        b = images[0].shape[0] // 2
        scale = mx.array([1.0 - t] * b + [t] * b, dtype=mx.float32).reshape(-1, 1, 1, 1)
        top = self.fusion_levels - 1
        net = _stack(feats[top], images[top], flows[top] * scale, None)
        feats[top] = images[top] = None
        mx.eval(net)
        for k in range(top):
            level = top - 1 - k
            up = self._conv(mx.pad(net, [(0, 0), (0, 1), (0, 1), (0, 0)]), f"u{k}", padding=0) + self.p[f"u{k}.b"]
            mx.eval(up)
            net = _stack(feats[level], images[level], flows[level] * scale, up)
            feats[level] = images[level] = None
            del up
            mx.eval(net)
            net = self._conv_act(net, f"m{k}")
            net = self._conv_act(net, f"r{k}")
        return (self._conv(net, "out", padding=0) + self.p["out.b"]).astype(mx.float32)

    def _forward(self, image1: mx.array, image2: mx.array, t: float) -> mx.array:
        """Both frames `[B, h, w, 3]` float32 -> the frame `[B, 3, h, w]`, float32, clamped to `[0, 1]`."""
        x = mx.concatenate([image1, image2])
        images = [x]
        for _ in range(self.levels - 1):
            images.append(_pool(images[-1]))
        images = [im.astype(self.dtype) for im in images]
        del x
        feats = self._extract(images)
        flows = self._flows(feats)
        del feats[self.fusion_levels :], images[self.fusion_levels :]
        return mx.clip(self._fuse(images, feats, flows, t), 0, 1).transpose(0, 3, 1, 2)

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor, timestep: float) -> torch.Tensor:
        """The frame at `timestep` of padded frames `[B, 3, H, W]` (float32, CPU), `[B, 3, H, W]` float32."""
        frames = [to_mx(im.float().permute(0, 2, 3, 1)) for im in (image1, image2)]
        return to_torch(self._forward(*frames, timestep))
