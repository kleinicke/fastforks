"""HITNet on Apple MLX, written in `mlx.core` operations (`MlxHitnet(net, dtype, ...)`).

`net.hitnet.HITNet.forward` as one compiled function, channels last: feature U-Net on both images as one batch,
then the level-init, propagation and refinement stages. The three cost ops (`hitnet_init_cost`, `hitnet_tile_sad`,
`hitnet_refine_sad`, `fastforks.kernels.graph_mlx.ops`) are Metal kernels with no `[n, C, h, w, D]` volume. The
hypotheses (d, dx, dy and 13 descriptors), disparities, argmin decisions and warp positions stay float32; the
convolutions run in the run dtype. The images are padded and scaled here (the runner passes the raw 0..255 pair).
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import ThreadDict, mx
from fastforks.kernels.conv_mlx import ops as conv_ops
from fastforks.kernels.graph_mlx import ops
from fastforks.shared import mlx_stereo
from fastforks.shared.mlx_stereo import Weights
from fastforks.shared.mlx_stereo import conv2d as _conv2d

if TYPE_CHECKING:
    from collections.abc import Callable

    from .net.hitnet import HITNet

__all__ = ["LAYOUT", "SOURCES", "MlxHitnet"]

LAYOUT = "hitnet-v1"
SOURCES = (Path(__file__), Path(mlx_stereo.__file__), Path(__file__).parent / "net" / "weights.py")
SLOPE = 0.2  # LeakyReLU slope of every activation of the released graphs
TILE = 4  # tile size of the hypotheses (pixels)
HYP = 16  # hypothesis channels
FIRST_REF_LEVEL = 2  # from this level on the init also sees the left features two scales up
REFINE_BLOCKS = 2  # residual blocks of a refinement stage per evaluated graph


_LOOKAHEAD = 1  # stages queued before waiting on the oldest


def lrelu(x: mx.array) -> mx.array:
    """LeakyReLU(0.2)."""
    return mx.maximum(x, SLOPE * x)


DIRECT_MIN_HW = 128 * 128  # smaller maps: launch-bound either way


def _direct(x: mx.array, c: tuple[mx.array, mx.array, int, int, int]) -> bool:
    """Whether the hand-written few-channel convolution takes `c` (MLX's own is 2-3x slower at 16-32 channels)."""
    w, _, stride, padding, dilation = c
    kh = w.shape[1]
    return (
        dilation == 1
        and kh == w.shape[2]
        and 2 * padding == kh - 1
        and x.shape[1] * x.shape[2] >= DIRECT_MIN_HW
        and conv_ops.direct_supported(w.shape[3], w.shape[0], (kh, kh), (stride, stride))
    )


_WINO_U = ThreadDict()  # id of a kernel -> its Winograd-domain weights


def _wino(x: mx.array, c: tuple[mx.array, mx.array, int, int, int]) -> mx.array | None:
    """The Winograd-domain weights of `c` where the fused Winograd convolution takes it, else None."""
    w, _, stride, padding, dilation = c
    if (
        stride != 1
        or w.shape[1:3] != (3, 3)
        or padding != dilation
        or x.shape[1] * x.shape[2] < DIRECT_MIN_HW
        or not conv_ops.wino_supported(w.shape[3], w.shape[0], (3, 3), (1, 1), x.dtype)
    ):
        return None
    hit = _WINO_U.get(id(w))
    if hit is None:
        hit = _WINO_U[id(w)] = (w, conv_ops.weights_padded(w, x.dtype))  # `w` stays referenced: its id is not reused
    return hit[1]


def conv2d(x: mx.array, c: tuple[mx.array, mx.array, int, int, int]) -> mx.array:
    """A 2-D convolution of `Weights.dilated` (NHWC), bias included."""
    if (u := _wino(x, c)) is not None:
        return conv_ops.wino(x, u, c[1], c[4], cout=c[0].shape[0])
    if _direct(x, c):
        w, b, stride, padding, _ = c
        return conv_ops.direct(x, w, b, (stride, stride), (padding, padding))
    return _conv2d(x, c)


def conv_lrelu(x: mx.array, c: tuple[mx.array, mx.array, int, int, int], residual: mx.array | None = None) -> mx.array:
    """`lrelu(conv2d(x, c) + residual)`, both fused into the hand-written convolution where it takes `c`."""
    if (u := _wino(x, c)) is not None:
        slope = mx.full((c[0].shape[0],), SLOPE, dtype=x.dtype)
        return conv_ops.wino(x, u, c[1], c[4], cout=c[0].shape[0], act=2, slope=slope, residual=residual)
    if _direct(x, c):
        w, b, stride, padding, _ = c
        slope = mx.full((w.shape[0],), SLOPE, dtype=x.dtype)
        return conv_ops.direct(x, w, b, (stride, stride), (padding, padding), act=2, slope=slope, residual=residual)
    y = _conv2d(x, c)
    return lrelu(y if residual is None else y + residual)


def _pw(x: mx.array, c: tuple[mx.array, mx.array]) -> mx.array:
    """A 1 x 1 convolution of NHWC `x` as one matrix product (`c`: weight `[O, I]`, bias)."""
    w, b = c
    return mx.addmm(b, x, w.T)


# `_input`'s pad, grey and scale: one thread per pixel of the padded batch (left, then right) in one pass over the two
# NCHW images; as MLX operations, five float32 copies of both (8 ms at 994 x 1482)
_IMAGES = """
const int h = left_shape[2], w = left_shape[3];
const uint gx = thread_position_in_grid.x, gy = thread_position_in_grid.y, n = thread_position_in_grid.z;
const device float* im = n == 0 ? left : right;
float c[3];
for (int k = 0; k < 3; ++k) {
    c[k] = int(gy) < h && int(gx) < w ? im[(size_t(k) * h + gy) * w + gx] : (n == 0 ? pad_left : pad_right);
}
// the padded size is the grid: no template argument per image size, so one Metal library for every size
device T* o = out + ((size_t(n) * threads_per_grid.y + gy) * threads_per_grid.x + gx) * CH;
if (CH == 1) {
    const float a = 0.299f * c[0];
    const float b = 0.587f * c[1];
    const float g = a + b;
    const float d = 0.114f * c[2];
    const float grey = g + d;
    const float t = grey * float(2.0f / 255.0f);
    o[0] = T(t - 1.0f);
} else {
    for (int k = 0; k < CH; ++k) {
        const float t = c[k] * float(2.0f / 255.0f);
        o[k] = T(t - 1.0f);
    }
}
"""


# `_up_merge`: one thread per pixel of the skip; its child `(kh, kw)` of the 2 x 2 transposed convolution (with bias and
# LeakyReLU), then the two 1 x 1 merge halves, summed in float32 (7 -> 2 ms per image at 512 x 744 -> 1024 x 1488)
_UP_MERGE = """
const uint X = thread_position_in_grid.x, Y = thread_position_in_grid.y, n = thread_position_in_grid.z;
const int h = x_shape[1], w = x_shape[2];
const device T* px = x + ((size_t(n) * h + Y / 2) * w + X / 2) * CIN;
const size_t at = ((size_t(n) * s_shape[1] + Y) * s_shape[2] + X);
const device T* ps = s + at * CS;
const int child = int((Y % 2) * 2 + X % 2) * CD;
float4 d[CD / 4];
for (int j = 0; j < CD / 4; ++j) {
    float4 acc = float4(bt[child + 4 * j], bt[child + 4 * j + 1], bt[child + 4 * j + 2], bt[child + 4 * j + 3]);
    for (int i = 0; i < CIN; ++i) {
        const device T* row = wt + i * (4 * CD) + child + 4 * j;
        acc += float(px[i]) * float4(row[0], row[1], row[2], row[3]);
    }
    const float4 r = float4(vec<T, 4>(acc));  // the roundings of the stored intermediates of the plain operations
    d[j] = float4(vec<T, 4>(max(r, 0.2f * r)));
}
float4 skip[CS / 4];
for (int j = 0; j < CS / 4; ++j) {
    skip[j] = float4(ps[4 * j], ps[4 * j + 1], ps[4 * j + 2], ps[4 * j + 3]);
}
for (int o = 0; o < CO; ++o) {
    float u = 0.0f;
    for (int j = 0; j < CD / 4; ++j) {
        const device T* row = wu + o * CD + 4 * j;
        u += dot(d[j], float4(row[0], row[1], row[2], row[3]));
    }
    float v = float(b[o]);
    for (int j = 0; j < CS / 4; ++j) {
        const device T* row = ws + o * CS + 4 * j;
        v += dot(skip[j], float4(row[0], row[1], row[2], row[3]));
    }
    const float y = float(T(float(T(u)) + float(T(v))));
    out[at * CO + o] = T(max(y, 0.2f * y));
}
"""


# `_refine_head`'s 1 x 1 convolution over `[features, hypothesis]` (bias, LeakyReLU) without storing the concatenation:
# 10 -> 5 ms for the head at 1024 x 1536
_JOIN = """
const size_t at = thread_position_in_grid.x;
const device T* pf = f + at * CF;
const device float* ph = hyp + at * CH;
float4 v[(CF + CH) / 4];
for (int j = 0; j < CF / 4; ++j) {
    v[j] = float4(pf[4 * j], pf[4 * j + 1], pf[4 * j + 2], pf[4 * j + 3]);
}
for (int j = 0; j < CH / 4; ++j) {
    v[CF / 4 + j] = float4(T(ph[4 * j]), T(ph[4 * j + 1]), T(ph[4 * j + 2]), T(ph[4 * j + 3]));
}
for (int o = 0; o < CO; ++o) {
    float y = float(b[o]);
    for (int j = 0; j < (CF + CH) / 4; ++j) {
        const device T* row = w + o * (CF + CH) + 4 * j;
        y += dot(v[j], float4(row[0], row[1], row[2], row[3]));
    }
    out[at * CO + o] = T(max(y, 0.2f * y));
}
"""


@functools.cache
def _kernel(name: str) -> Any:  # noqa: ANN401 - an `mx.fast` kernel
    if name == "images":
        return mx.fast.metal_kernel(
            name="hitnet_images",
            input_names=["left", "right", "pad_left", "pad_right"],
            output_names=["out"],
            source=_IMAGES,
        )
    if name == "join":
        return mx.fast.metal_kernel(
            name="hitnet_join", input_names=["f", "hyp", "w", "b"], output_names=["out"], source=_JOIN
        )
    return mx.fast.metal_kernel(
        name="hitnet_up_merge",
        input_names=["x", "s", "wt", "bt", "wu", "ws", "b"],
        output_names=["out"],
        source=_UP_MERGE,
    )


def _upsample_hyp(hyp: mx.array, dmul: float, coef: float) -> mx.array:
    """2x tile upsampling of `[n, h, w, 16]`: `d' = dmul d + coef (+-dx +- dy)` per child, the rest nearest."""
    return ops.hitnet_upsample(hyp, dmul, coef)


class MlxHitnet:
    """The network `net` (eval, float32 weights) in `dtype` (the name): one compiled function per image size."""

    def __init__(self, net: HITNet, dtype: str, *, pad_multiple: int, pad_value: float, pad_value_right: float) -> None:
        """Copy the weights of `net` to MLX; the padding is the variant's (`Params`)."""
        self.dtype = getattr(mx, dtype)
        self.in_ch = int(net.in_ch)
        self.pad_multiple = pad_multiple
        self.pads = ((pad_value + 1.0) * 127.5, (pad_value_right + 1.0) * 127.5)
        w = Weights(self.dtype)
        fe: Any = net.fe
        n = int(fe.n)
        self.n = n
        self.down1 = [self._conv(w, c) for c in fe.conv_down_1]
        self.down = [self._conv(w, c) for c in fe.conv_down]
        self.up1n, self.up2n = self._conv(w, fe.conv_up_1n), self._conv(w, fe.conv_up_2n)
        self.upsample = [self._deconv(w, c) for c in fe.conv_upsample]
        self.up0 = [self._merge(w, c) for c in fe.conv_up_0]
        self.up1 = [self._conv(w, c) for c in fe.conv_up_1]
        self.up2 = [self._conv(w, c) for c in fe.conv_up_2]
        self.levels: list[dict[str, Any]] = []
        inits: Any = net.init
        props: Any = net.prop
        for init, prop in zip(inits, props, strict=True):
            self.levels.append(
                {
                    "max_disp": int(init.max_disp),
                    "reduce": self._conv(w, init.conv_reduce),
                    "embed": self._pointwise(w, init.conv_embedding),
                    "hyp": self._pointwise(w, init.conv_hyp),
                    "neighbors": self._pointwise(w, prop.conv_neighbors),
                    "prop": self._resnet(w, prop.prop),
                    "nh": int(prop.nh),
                }
            )
        self.refine: list[dict[str, Any]] = [
            {
                "sad_scale": r.sad_scale,
                "conv1x1": self._pointwise(w, r.conv1x1),
                "net": self._resnet(w, r.refiner),
            }
            for r in net.refine
        ]
        mx.eval(self._arrays())
        self._pending: list[mx.array] = []
        self._fns: dict[str, Callable[..., mx.array]] = {}

    @staticmethod
    def _conv(w: Weights, conv: Any) -> tuple[mx.array, mx.array, int, int, int]:  # noqa: ANN401 - torch module
        return (*w.conv(conv), int(conv.dilation[0]))

    @staticmethod
    def _pointwise(w: Weights, conv: Any) -> tuple[mx.array, mx.array]:  # noqa: ANN401
        cout, cin = int(conv.weight.shape[0]), int(conv.weight.shape[1])
        return (
            w.a((cout, cin), lambda: conv.weight.detach().float().numpy().reshape(cout, cin)),
            w.a((cout,), lambda: conv.bias.detach().float().numpy()),
        )

    @staticmethod
    def _merge(w: Weights, conv: Any) -> tuple[mx.array, mx.array, mx.array]:  # noqa: ANN401
        """The 1 x 1 convolution over `[upsampled, skip]` as two matrices `[O, I / 2]` and the bias."""
        cout, cin = int(conv.weight.shape[0]), int(conv.weight.shape[1])
        half = cin // 2
        return (
            w.a((cout, half), lambda: conv.weight.detach().float().numpy().reshape(cout, cin)[:, :half]),
            w.a((cout, half), lambda: conv.weight.detach().float().numpy().reshape(cout, cin)[:, half:]),
            w.a((cout,), lambda: conv.bias.detach().float().numpy()),
        )

    @staticmethod
    def _deconv(w: Weights, conv: Any) -> tuple[mx.array, mx.array]:  # noqa: ANN401
        """A 2 x 2 stride-2 transposed convolution as a matrix `[Cin, 2 2 Cout]` (tile rows: (kh, kw, Cout))."""
        cin, cout = int(conv.weight.shape[0]), int(conv.weight.shape[1])
        return (
            w.a((cin, 4 * cout), lambda: conv.weight.detach().float().numpy().transpose(0, 2, 3, 1).reshape(cin, -1)),
            w.a((4 * cout,), lambda: np.tile(conv.bias.detach().float().numpy(), 4)),
        )

    def _resnet(self, w: Weights, m: Any) -> tuple[Any, ...]:  # noqa: ANN401
        return (
            self._conv(w, m.conv1),
            [(self._conv(w, r.conv1), self._conv(w, r.conv2)) for r in m.res],
            self._conv(w, m.convn),
        )

    def _arrays(self) -> list[mx.array]:
        found: list[mx.array] = []

        def walk(v: object) -> None:
            if isinstance(v, mx.array):
                found.append(v)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    walk(x)
            elif isinstance(v, dict):
                walk(list(v.values()))

        walk(list(vars(self).values()))
        return found

    @staticmethod
    def _run_resnet(x: mx.array, m: tuple[Any, ...]) -> mx.array:
        first, blocks, last = m
        x = conv_lrelu(x, first)
        for c1, c2 in blocks:
            x = conv_lrelu(conv_lrelu(x, c1), c2, x)
        return conv2d(x, last)

    def _input(self, left: mx.array, right: mx.array) -> mx.array:
        """Pad, scale and the first feature layer of both images (one batch)."""
        h, w = left.shape[2], left.shape[3]
        m = self.pad_multiple
        hp, wp, ch = h + -h % m, w + -w % m, 1 if self.in_ch == 1 else 3
        x = _kernel("images")(
            inputs=[mx.contiguous(left), mx.contiguous(right), mx.array(self.pads[0]), mx.array(self.pads[1])],
            template=[("T", self.dtype), ("CH", ch)],
            grid=(wp, hp, 2),
            threadgroup=(32, 8, 1),
            output_shapes=[(2, hp, wp, ch)],
            output_dtypes=[self.dtype],
        )[0]
        return lrelu(conv2d(x, self.down1[0]))

    def _down(self, x: mx.array, i: int) -> mx.array:
        """Skip `i + 1` of the contracting path."""
        return conv_lrelu(conv_lrelu(x, self.down[i]), self.down1[i + 1])

    def _bottom(self, x: mx.array) -> mx.array:
        return conv_lrelu(conv_lrelu(x, self.up1n), self.up2n)

    def _up_merge(self, x: mx.array, s: mx.array, i: int) -> mx.array:
        """`lrelu(conv_up_0(cat(lrelu(deconv(x)), s)))` as one Metal kernel (`_UP_MERGE`)."""
        wt, bt = self.upsample[i]
        wu, ws, b = self.up0[i]
        shape = (*s.shape[:3], wu.shape[0])
        return _kernel("up_merge")(
            inputs=[x, s, wt, bt, wu, ws, b],
            template=[
                ("T", x.dtype),
                ("CIN", x.shape[3]),
                ("CD", wu.shape[1]),
                ("CS", s.shape[3]),
                ("CO", wu.shape[0]),
            ],
            grid=(s.shape[2], s.shape[1], s.shape[0]),
            threadgroup=(32, 8, 1),
            output_shapes=[shape],
            output_dtypes=[x.dtype],
        )[0]

    def _up_convs(self, x: mx.array, i: int) -> mx.array:
        return conv_lrelu(conv_lrelu(x, self.up1[i]), self.up2[i])

    def _embed(self, lv: dict[str, Any], fl: mx.array, fr: mx.array) -> tuple[mx.array, mx.array]:
        """Left tile embedding (stride 4) and right embedding (stride (4, 1): every pixel)."""
        w, b, _, _, _ = lv["reduce"]
        lt = lrelu(_pw(lrelu(mx.conv2d(fl, w, stride=TILE) + b), lv["embed"]))
        fr = mx.pad(fr, [(0, 0), (0, 0), (1, 2), (0, 0)])
        rt = lrelu(_pw(lrelu(mx.conv2d(fr, w, stride=(TILE, 1)) + b), lv["embed"]))
        return lt, rt

    def _init(self, lv: dict[str, Any], fl: mx.array, fr: mx.array, ref: mx.array | None) -> mx.array:
        """Hypothesis `[n, h, w, 16]` float32 of the level: `[d, 0, 0, 13 descriptor channels]`."""
        lt, rt = self._embed(lv, fl, fr)
        d, cmin = ops.hitnet_init_cost(lt, rt, lv["max_disp"])  # [n, 1, h, w] float32 each (one channel: NHWC = NCHW)
        n, _, h, wd = d.shape
        d, cmin = d.reshape(n, h, wd, 1), cmin.reshape(n, h, wd, 1)
        p = lrelu(_pw(mx.concatenate([cmin.astype(lt.dtype), lt if ref is None else ref], axis=-1), lv["hyp"]))
        z = mx.zeros_like(d)
        return mx.concatenate([d, z, z, p.astype(mx.float32)], axis=-1)

    def _prop(self, lv: dict[str, Any], hyps: list[mx.array], fl: mx.array, fr: mx.array) -> mx.array:
        """Propagated hypothesis: tile costs, ResNet update, the hypothesis of the smallest predicted weight."""
        parts = []
        for hp in hyps:
            nchw = hp.transpose(0, 3, 1, 2)  # planes; all 16, as MLX passes a tiny input as `constant`
            cost = ops.hitnet_tile_sad(nchw, fl, fr).astype(fl.dtype)  # [n, h, w, 64]
            parts += [hp.astype(fl.dtype), lrelu(_pw(cost, lv["neighbors"]))]
        x = self._run_resnet(mx.concatenate(parts, axis=-1), lv["prop"]).astype(mx.float32)
        nh = lv["nh"]
        new = [hyps[i] + x[..., (HYP + 1) * i : (HYP + 1) * i + HYP] for i in range(nh)]
        if nh == 1:
            return new[0]
        sel = mx.argmin(
            mx.concatenate([x[..., (HYP + 1) * i + HYP : (HYP + 1) * (i + 1)] for i in range(nh)], axis=-1), axis=-1
        )
        out = new[0]
        for i in range(1, nh):
            out = mx.where((sel == i)[..., None], new[i], out)
        return out

    def _refine_head(self, r: int, hyp: mx.array, fl: mx.array, fr: mx.array) -> mx.array:
        """Refinement stage `r` up to its first convolution."""
        st = self.refine[r]
        if st["sad_scale"] is not None:  # the last 3 feature channels become the warp SADs at offsets 0, +1, -1
            n, h, wd, _ = hyp.shape
            d = (hyp[..., 0:1] * st["sad_scale"]).reshape(n, 1, h, wd)
            fl = mx.concatenate([fl[..., :-3], ops.hitnet_refine_sad(d, fl, fr, out=fl.dtype)], axis=-1)
        w, b = st["conv1x1"]
        x = _kernel("join")(
            inputs=[fl, hyp, w, b],
            template=[("T", fl.dtype), ("CF", fl.shape[3]), ("CH", hyp.shape[3]), ("CO", w.shape[0])],
            grid=(hyp.shape[0] * hyp.shape[1] * hyp.shape[2], 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*hyp.shape[:3], w.shape[0])],
            output_dtypes=[fl.dtype],
        )[0]
        return conv_lrelu(x, st["net"][0])

    def _refine_blocks(self, r: int, lo: int, hi: int, x: mx.array) -> mx.array:
        for c1, c2 in self.refine[r]["net"][1][lo:hi]:
            x = conv_lrelu(conv_lrelu(x, c1), c2, x)
        return x

    def _refine_tail(self, r: int, x: mx.array, hyp: mx.array) -> mx.array:
        """Last convolution, the residual add and (but for the last stage) the 2x tile upsampling."""
        hyp = hyp + conv2d(x, self.refine[r]["net"][2]).astype(mx.float32)
        return _upsample_hyp(hyp, 1.0, 0.5) if r < len(self.refine) - 1 else hyp

    def _level(self, k: int, hyp: mx.array, fl: mx.array, fr: mx.array, ref: mx.array) -> mx.array:
        """Level `k`: its init (`ref`: the left features two scales up, from level 2 on) and propagation.

        The propagation takes the upsampled hypothesis `hyp` of the level before as a second candidate.
        """
        lv = self.levels[k]
        hi = self._init(lv, fl, fr, None if k < FIRST_REF_LEVEL else ref)
        return self._prop(lv, [hi] if k == 0 else [hi, _upsample_hyp(hyp, 2.0, 2.0)], fl, fr)

    def _run(self, key: str, fn: Callable[..., mx.array], *args: mx.array) -> mx.array:
        """`fn(*args)` as its own compiled graph, evaluated now (queueing raised the peak 30 %).

        MLX frees a command buffer's transients only when it completes, so one graph for the whole network
        holds every layer's activations to the end.
        """
        compiled = self._fns.get(key)
        if compiled is None:
            compiled = self._fns[key] = mx.compile(fn)
        out = compiled(*args)
        mx.async_eval(out)
        self._pending.append(out)
        if len(self._pending) > _LOOKAHEAD:
            mx.eval(self._pending.pop(0))
        return out

    def __call__(self, left: mx.array, right: mx.array) -> mx.array:
        """Disparity `[1, H, W]` (float32, lazy) of the raw float32 pair `[1, 3, H, W]` (0..255, any size)."""
        h, w = left.shape[2], left.shape[3]
        x = self._run("in", self._input, left, right)
        skips = [x]
        for i in range(self.n):
            x = self._run(f"down{i}", functools.partial(self._down, i=i), x)
            skips.append(x)
        x = self._run("bottom", self._bottom, x)
        feats = [x]
        for i in range(self.n - 1, 0, -1):
            x = self._run(f"upm{i}", functools.partial(self._up_merge, i=i), x, skips[i])
            x = self._run(f"upc{i}", functools.partial(self._up_convs, i=i), x)
            feats.append(x)
        # the full-resolution level one image at a time: its transients are 4x the output, the pair's would be 8x
        halves = []
        for j in range(2):
            y = self._run("upm0", functools.partial(self._up_merge, i=0), x[j : j + 1], skips[0][j : j + 1])
            halves.append(self._run("upc0", functools.partial(self._up_convs, i=0), y))
        del skips, x, y
        fl, fr = [f[:1] for f in feats], [f[1:] for f in feats]
        fl.append(halves[0])
        fr.append(halves[1])
        hyp = mx.zeros(())
        for k in range(len(self.levels)):
            ref = fl[max(k - 2, 0)]
            hyp = self._run(f"level{k}", functools.partial(self._level, k), hyp, fl[k], fr[k], ref)
        base = len(self.levels) - 3
        for r in range(len(self.refine)):
            x = self._run(f"rh{r}", functools.partial(self._refine_head, r), hyp, fl[base + r], fr[base + r])
            blocks = len(self.refine[r]["net"][1])
            for lo in range(0, blocks, REFINE_BLOCKS):
                part = functools.partial(self._refine_blocks, r, lo, lo + REFINE_BLOCKS)
                x = self._run(f"rb{r}.{lo}", part, x)
            hyp = self._run(f"rt{r}", functools.partial(self._refine_tail, r), x, hyp)
        self._pending.clear()
        return hyp[:, :h, :w, 0]
