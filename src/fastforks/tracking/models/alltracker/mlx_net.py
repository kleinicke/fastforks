"""AllTracker in MLX operations, no exported graph.

Dense point tracking as multi-frame optical flow at 1/8 resolution (`net/alltracker.py`): a per-frame encoder (ConvNeXt
stages with split flow / context features, or the tiny model's RAFT-style ResNet with instance norms), then 16-frame
windows of `iters` refinement steps against an anchor frame. A step looks up the all-pairs correlation of the anchor
around the current flow (5 pyramid levels, 9 x 9 windows), encodes it with the flow (`MotionEncoder`), mixes it with the
anchor's features (`compressor`), and refines it with three pairs of attention over the 16 frames of every pixel and a
ConvNeXt block; two heads add to the flow and the visibility / confidence logits. Only the last step's convex 8x
upsampling mask is computed, and only at the four pixels each query needs.

Beside the layers, the port differs from the exported graph in these places:

- The correlation pyramid is a matrix product per level (the anchor against the area-pooled features of the window, once
  per window); a Metal kernel reads each pixel's 10 x 10 patch of every level and blends the 9 x 9 bilinear windows
  (the border-padded `grid_sample` of the graph equals clamped integer taps blended by the fractional part of the
  unclamped centre), in float32 coordinates, writing the 405 channels padded to 416 (an even width the first conv's
  GEMM likes).
- The dense 3 x 3 convolutions of the motion encoder (`ub.c2`, `ub.f1`, `ub.f2`, `ub.mot`), the heads (`hd`) and the
  tiny encoder's fusion (`enc.conv2`) run in float32 in a float16 run: MLX takes Winograd for them (stride 1, channels
  multiples of 32, at least 4096 positions) and float16 Winograd is ~17x less accurate than its direct convolution;
  float32 Winograd costs about the same as float16 Winograd. Golden ablations (float16, one group cast to float16,
  mean | diff| of the golden's tracks, none 0.00050 alltracker / 0.00039 tiny): `ub.c2` 0.00054 / 0.00063, `ub.f1` +
  `ub.f2` 0.00074 / 0.00084, `ub.mot` 0.00055 / 0.00085, `hd` 0.00060 / 0.00070, `enc.conv2` - / 0.00064; all together
  0.0010 / 0.0014 (tiny's p99 0.0119 is over its bound 0.0099). The upsampling mask's convolution (`up.1`) and the
  compressor's flow / visibility terms did not move either golden: they run in the run dtype.
- The motion encoder's last convolution gets two zero output channels (128 outputs: the flow joins at the compressor),
  the compressor is split by input (flow features, motion, tiny flow / visibility terms, the window-constant context
  term with its bias), layer scales are folded into the MLP weights, the attention scale into the query projection, the
  heads' first convolutions are one 512-output convolution and their second a block-diagonal one.
- The query evaluation is one Metal kernel (softmax over the 9 neighbours, the four bilinear taps) instead of the
  upsampled flow of every frame.

The flow, the visibility logits, the coordinates and the lookup positions stay float32 whatever the run dtype, as do the
norm statistics, the attention softmax and the instance-norm statistics; the rest runs in the run dtype.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import metal_kernel, mx
from fastforks.kernels.graph_mlx import ops

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


LAYOUT = "alltracker-v1"
SOURCES = (Path(__file__),)

DIM = 128  # flow / context feature channels
LEVELS, RADIUS = 5, 4  # correlation pyramid levels, window radius
TAPS = (2 * RADIUS + 1) ** 2  # 81 correlations per level
CORR = LEVELS * TAPS  # 405
CORR_PAD = 416  # the lookup's channels, zero padded to a multiple of 32
WINDOW, STRIDE = 16, 8  # frames per window, the windows' stride (upstream inference)
HEADS = 8
BLOCKS = 3  # pairs of (attention over time, ConvNeXt block)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
VIS_POWER = math.log(0.5) / math.log(0.6)  # maps upstream's 0.6 visibility threshold to 0.5
CHUNK = 4  # frames per encoder call
SAMPLE_CHUNK = 1 << 16  # query points per sampling kernel call

_FP32_PREFIXES = ("ub.c2.", "ub.f1.", "ub.f2.", "ub.mot.", "hd.", "enc.conv2.")


def fp32(k: str) -> bool:
    """Arrays kept float32 whatever the run dtype.

    The dense 3 x 3 convolutions' weights and biases of the motion encoder, the heads and the tiny encoder's fusion (see
    the module docstring).
    """
    return k.startswith(_FP32_PREFIXES)


# --------------------------------------------------------------------------- conversion


class _Converter:
    """The checkpoint's tensors as float32 numpy, each read once; `put` stores float32 arrays."""

    def __init__(self, state: Mapping[str, np.ndarray]) -> None:
        self.state = state
        self.used: set[str] = set()
        self.out: dict[str, mx.array] = {}

    def take(self, k: str) -> np.ndarray:
        self.used.add(k)
        return np.asarray(self.state[k], np.float32)

    def drop(self, k: str) -> None:
        """A tensor that cannot matter: a conv bias before an instance norm (its mean removes it)."""
        self.used.add(k)

    def put(self, k: str, a: np.ndarray) -> None:
        self.out[k] = mx.array(np.ascontiguousarray(a, dtype=np.float32))

    def linear(self, name: str, src: str, *, scale: float = 1.0) -> None:
        """A Linear `[out, in]` as `[in, out]` (+ the bias)."""
        self.put(f"{name}.w", self.take(f"{src}.weight").T * scale)
        self.put(f"{name}.b", self.take(f"{src}.bias") * scale)

    def conv1x1(self, name: str, src: str, *, scale: float = 1.0, rows: int | None = None) -> None:
        """A 1 x 1 conv `[out, in, 1, 1]` as `[in, out]` (zero padded to `rows` inputs), + the bias."""
        w = self.take(f"{src}.weight")[:, :, 0, 0].T * scale
        if rows is not None:
            w = np.concatenate([w, np.zeros((rows - w.shape[0], w.shape[1]), np.float32)])
        self.put(f"{name}.w", w)
        self.put(f"{name}.b", self.take(f"{src}.bias") * scale)

    def conv(self, name: str, src: str, *, bias: bool = True) -> None:
        """A conv `[out, in, kh, kw]` as OHWI (+ the bias; none: it is dropped)."""
        self.put(f"{name}.w", self.take(f"{src}.weight").transpose(0, 2, 3, 1))
        if bias:
            self.put(f"{name}.b", self.take(f"{src}.bias"))
        else:
            self.drop(f"{src}.bias")

    def patchify(self, name: str, src: str) -> None:
        """A stride-k k x k conv as a matmul over `(kh, kw, c)` patches."""
        w = self.take(f"{src}.weight")
        o, i, kh, kw = w.shape
        self.put(f"{name}.w", w.transpose(2, 3, 1, 0).reshape(kh * kw * i, o))
        self.put(f"{name}.b", self.take(f"{src}.bias"))

    def norm(self, name: str, src: str) -> None:
        self.put(f"{name}.g", self.take(f"{src}.weight"))
        self.put(f"{name}.b", self.take(f"{src}.bias"))

    def cn2d(self, name: str, src: str) -> None:
        """A ConvNeXt block: depthwise 7 x 7, LayerNorm, MLP with the layer scale folded into its second layer."""
        w = self.take(f"{src}.block.0.weight")[:, 0]  # [C, 7, 7]
        self.put(f"{name}.dw.w", w.transpose(1, 2, 0))
        self.put(f"{name}.dw.b", self.take(f"{src}.block.0.bias"))
        self.norm(f"{name}.ln", f"{src}.block.2")
        self.linear(f"{name}.fc1", f"{src}.block.3")
        ls = self.take(f"{src}.layer_scale").reshape(-1)
        self.put(f"{name}.fc2.w", self.take(f"{src}.block.5.weight").T * ls)
        self.put(f"{name}.fc2.b", self.take(f"{src}.block.5.bias") * ls)

    def cn1d(self, name: str, src: str) -> None:
        """Attention over time: q / k / v in one GEMM (the attention scale in q), the MLP, the layer scale."""
        a, m = f"{src}.block.attn", f"{src}.block.mlp"
        scale = (DIM // HEADS) ** -0.5  # 0.25: exact in every dtype
        self.put(
            f"{name}.qkv.w",
            np.concatenate([self.take(f"{a}.to_q.weight").T * scale, self.take(f"{a}.to_kv.weight").T], 1),
        )
        self.put(f"{name}.qkv.b", np.concatenate([self.take(f"{a}.to_q.bias") * scale, self.take(f"{a}.to_kv.bias")]))
        self.linear(f"{name}.o", f"{a}.to_out")
        self.linear(f"{name}.fc1", f"{m}.fc1")
        self.linear(f"{name}.fc2", f"{m}.fc2")
        self.put(f"{name}.ls", self.take(f"{src}.layer_scale").reshape(-1))

    def convnext(self) -> None:
        self.patchify("enc.stem", "cnn.features.0.0")
        self.norm("enc.stem.ln", "cnn.features.0.1")
        for stage, count in ((1, 3), (3, 3), (5, 9)):
            for k in range(count):
                self.cn2d(f"enc.s{stage}.{k}", f"cnn.features.{stage}.{k}")
        self.norm("enc.d1.ln", "cnn.features.2.0")
        self.patchify("enc.d1", "cnn.features.2.1")
        self.norm("enc.d2.ln", "cnn.features.4.0")
        self.conv("enc.d2", "cnn.features.4.1")
        self.conv1x1("enc.dot", "dot_conv")

    def basic(self) -> None:
        self.conv("enc.conv1", "fnet.conv1", bias=False)
        for i in range(1, 5):
            for j in range(2):
                src, name = f"fnet.layer{i}.{j}", f"enc.l{i}.{j}"
                self.conv(f"{name}.c1", f"{src}.conv1", bias=False)
                self.conv(f"{name}.c2", f"{src}.conv2", bias=False)
                if f"{src}.downsample.0.weight" in self.state:
                    self.put(f"{name}.ds.w", self.take(f"{src}.downsample.0.weight")[:, :, 0, 0].T)
                    self.drop(f"{src}.downsample.0.bias")
        self.conv("enc.conv2", "fnet.conv2", bias=False)
        self.conv1x1("enc.conv3", "fnet.conv3")

    def update(self) -> None:
        u, me = "update_block", "update_block.motion_encoder"
        self.conv1x1("ub.c1", f"{me}.convc1", rows=CORR_PAD)
        self.conv("ub.c2", f"{me}.convc2")
        self.conv("ub.f1", f"{me}.convf1")
        self.conv("ub.f2", f"{me}.convf2")
        # the motion conv's 126 outputs padded to 128 (the two flow channels join at the compressor)
        mw, mb = self.take(f"{me}.conv.weight"), self.take(f"{me}.conv.bias")
        self.put("ub.mot.w", np.concatenate([mw, np.zeros((2, *mw.shape[1:]), np.float32)]).transpose(0, 2, 3, 1))
        self.put("ub.mot.b", np.concatenate([mb, np.zeros(2, np.float32)]))
        wc = self.take(f"{u}.compressor.weight")[:, :, 0, 0]  # inputs: flowfeat, ctxfeat, motion 126, flow 2, visconf 2
        self.put("ub.cmp.wa", wc[:, :DIM].T)
        self.put("ub.cmp.wc", wc[:, DIM : 2 * DIM].T)
        self.put("ub.cmp.wm", np.concatenate([wc[:, 2 * DIM : 3 * DIM - 2].T, np.zeros((2, DIM), np.float32)]))
        self.put("ub.cmp.wf", wc[:, 3 * DIM - 2 : 3 * DIM].T)
        self.put("ub.cmp.wv", wc[:, 3 * DIM : 3 * DIM + 2].T)
        self.put("ub.cmp.b", self.take(f"{u}.compressor.bias"))
        for k in range(BLOCKS):
            self.cn1d(f"ub.a{k}", f"{u}.refine.{2 * k}")
            self.cn2d(f"ub.s{k}", f"{u}.refine.{2 * k + 1}")
        self.conv1x1("ub.final", f"{u}.final_conv")
        # the two heads: first convs as one 512-output conv, second as one block-diagonal conv
        hw = [self.take(f"{h}.0.weight") for h in ("flow_head", "visconf_head")]
        hb = [self.take(f"{h}.0.bias") for h in ("flow_head", "visconf_head")]
        self.put("hd.1.w", np.concatenate(hw).transpose(0, 2, 3, 1))
        self.put("hd.1.b", np.concatenate(hb))
        w2 = np.zeros((4, 3, 3, 4 * DIM), np.float32)
        w2[:2, :, :, : 2 * DIM] = self.take("flow_head.2.weight").transpose(0, 2, 3, 1)
        w2[2:, :, :, 2 * DIM :] = self.take("visconf_head.2.weight").transpose(0, 2, 3, 1)
        self.put("hd.2.w", w2)
        self.put("hd.2.b", np.concatenate([self.take("flow_head.2.bias"), self.take("visconf_head.2.bias")]))
        self.conv("up.1", "upsample_weight.0")
        self.conv1x1("up.2", "upsample_weight.2", scale=0.25)
        self.put("time", self.take("time_emb")[0])


def prepare(state: Mapping[str, Any], *, tiny: bool) -> dict[str, mx.array]:
    """The checkpoint (torch tensors, upstream's names) -> float32 arrays: OHWI convs, `[in, out]` linear weights."""
    c = _Converter(state)
    if tiny:
        c.basic()
    else:
        c.convnext()
    c.update()
    left = {k for k in state if not k.endswith("num_batches_tracked")} - c.used
    if left:
        msg = f"alltracker: checkpoint tensors not converted: {sorted(left)[:5]}"
        raise ValueError(msg)
    return c.out


# --------------------------------------------------------------------------- host tables


def _bilinear(out: int, n: int, *, align: bool) -> np.ndarray:
    """`[out, n]` weights of `F.interpolate(mode="bilinear")` along one axis (no antialias)."""
    i = np.arange(out, dtype=np.float64)
    if align:
        src = i * (n - 1) / (out - 1) if out > 1 else np.zeros(1)
    else:
        src = np.maximum((i + 0.5) * (n / out) - 0.5, 0.0)
    i0 = np.minimum(np.floor(src).astype(np.int64), n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    lam = (src - i0).astype(np.float32)
    m = np.zeros((out, n), np.float32)
    np.add.at(m, (np.arange(out), i0), 1 - lam)
    np.add.at(m, (np.arange(out), i1), lam)
    return m


def _area(out: int, n: int) -> np.ndarray:
    """`[out, n]` weights of `F.interpolate(mode="area")` (adaptive average pooling) along one axis."""
    m = np.zeros((out, n), np.float32)
    for o in range(out):
        a, b = (o * n) // out, -((-(o + 1) * n) // out)
        m[o, a:b] = 1.0 / (b - a)
    return m


# --------------------------------------------------------------------------- operations


@mx.compile
def _gelu(y: mx.array) -> mx.array:
    """Exact GELU, computed in float32."""
    x = y.astype(mx.float32)
    return (0.5 * x * (1 + mx.erf(x * 0.7071067811865476))).astype(y.dtype)


@mx.compile
def _gelu_tanh(y: mx.array) -> mx.array:
    """Tanh-approximated GELU, computed in float32."""
    x = y.astype(mx.float32)
    return (0.5 * x * (1 + mx.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))).astype(y.dtype)


@mx.compile
def _relu(x: mx.array) -> mx.array:
    return mx.maximum(x, 0)


@mx.compile
def _bias_relu(y: mx.array, b: mx.array) -> mx.array:
    return mx.maximum(y + b, 0)


@mx.compile
def _bias_relu_as(y: mx.array, b: mx.array, like: mx.array) -> mx.array:
    """`relu(y + b)` in `y`'s dtype, rounded to `like`'s."""
    return mx.maximum(y + b, 0).astype(like.dtype)


@mx.compile
def _flow_terms(x: mx.array, flow: mx.array, vis: mx.array, wf: mx.array, wv: mx.array) -> mx.array:
    """`x` plus the compressor's flow and visibility terms (`[N, 2]` float32 against `[2, C]`)."""
    y = x.astype(mx.float32)
    y = y + flow[:, 0:1] * wf[0] + flow[:, 1:2] * wf[1] + vis[:, 0:1] * wv[0] + vis[:, 1:2] * wv[1]
    return y.astype(x.dtype)


@mx.compile
def _heads_update(flow: mx.array, vis: mx.array, d: mx.array) -> tuple[mx.array, mx.array]:
    """The heads' float32 outputs `d` `[S, P, 4]` added to the flow and visibility states."""
    return flow + d[..., :2], vis + d[..., 2:]


@mx.compile
def _tail1d(t: mx.array, x1: mx.array, m: mx.array, ls: mx.array) -> mx.array:
    """`t + layer_scale * (x1 + m)`: upstream's attention block returns its own residual, the layer scale follows."""
    y = t.astype(mx.float32) + ls * (x1.astype(mx.float32) + m.astype(mx.float32))
    return y.astype(t.dtype)


def _normalized(y: mx.array) -> mx.array:
    """`y` (float32 NHWC) with zero mean and unit variance over each frame's pixels (eps 1e-5)."""
    # the mean as MLX computes it (sum times 1 / count), the factor an array: a scalar is written into the fused
    # kernel's source (one Metal library per encoder level, each about 0.25 s of a first-ever call)
    inv = mx.full((y.shape[-1],), 1.0 / (y.shape[1] * y.shape[2]), mx.float32)
    d = y - y.sum((1, 2), keepdims=True) * inv
    return d * mx.rsqrt(mx.square(d).sum((1, 2), keepdims=True) * inv + 1e-5)


@mx.compile
def _inorm_relu(x: mx.array) -> mx.array:
    """Instance norm (float32 statistics over each frame's pixels) and ReLU."""
    return mx.maximum(_normalized(x.astype(mx.float32)), 0).astype(x.dtype)


@mx.compile
def _inorm(x: mx.array) -> mx.array:
    return _normalized(x.astype(mx.float32)).astype(x.dtype)


@mx.compile
def _res_relu(skip: mx.array, x: mx.array) -> mx.array:
    return mx.maximum(skip + x, 0)


# the correlation windows: one SIMD group per (level, frame, pixel); the 10 x 10 integer taps of the level's
# correlation map (clamped to the map: `grid_sample`'s border padding), blended by the fractional part of the centre
_LOOKUP_SRC = """
    constexpr uint SZ = 2 * R + 2, NT = 2 * R + 1;
    threadgroup float patch[SGS][SZ * SZ];
    uint item = thread_position_in_grid.x / 32;
    if (item >= L * S * P) return;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint n = item % P, ls = item / P, s = ls % S, l = ls / S;
    const device T* vol = vol0;
    int hl = H0, wl = W0;
    PICK_LEVEL
    size_t row = size_t(s) * P + n;
    float cx = (float(n % W) + flow[row * 2]) / float(1u << l);
    float cy = (float(n / W) + flow[row * 2 + 1]) / float(1u << l);
    if (!isfinite(cx) || !isfinite(cy)) { cx = 0.0f; cy = 0.0f; }
    cx = clamp(cx, -1.0e6f, 1.0e6f);
    cy = clamp(cy, -1.0e6f, 1.0e6f);
    float x0 = floor(cx), y0 = floor(cy), ax = cx - x0, ay = cy - y0;
    int ix = int(x0) - R, iy = int(y0) - R;
    const device T* base = vol + row * size_t(hl * wl);
    float scale = sc[0];
    for (uint pos = lane; pos < SZ * SZ; pos += 32) {
        int x = clamp(ix + int(pos / SZ), 0, wl - 1), y = clamp(iy + int(pos % SZ), 0, hl - 1);
        patch[sg][pos] = float(base[y * wl + x]) * scale;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float w00 = (1.0f - ax) * (1.0f - ay), w10 = ax * (1.0f - ay), w01 = (1.0f - ax) * ay, w11 = ax * ay;
    device auto* o = out + row * CO + l * NT * NT;
    for (uint k = lane; k < NT * NT; k += 32) {
        uint i = k / NT, j = k - i * NT, d = i * SZ + j;
        o[k] = w00 * patch[sg][d] + w10 * patch[sg][d + SZ] + w01 * patch[sg][d + 1] + w11 * patch[sg][d + SZ + 1];
    }
    if (l == L - 1)
        for (uint k = lane; k < CO - L * NT * NT; k += 32) out[row * CO + L * NT * NT + k] = 0.0f;
"""
_LOOKUP: dict[int, Callable[..., list[mx.array]]] = {}


def _lookup_kernel(levels: int) -> Callable[..., list[mx.array]]:
    if levels not in _LOOKUP:
        pick = "\n".join(f"if (l == {i}) {{ vol = vol{i}; hl = H{i}; wl = W{i}; }}" for i in range(levels))
        _LOOKUP[levels] = metal_kernel(
            name=f"alltracker_lookup_l{levels}",
            input_names=[*(f"vol{i}" for i in range(levels)), "flow", "sc"],
            output_names=["out"],
            source=_LOOKUP_SRC.replace("PICK_LEVEL", pick),
        )
    return _LOOKUP[levels]


def corr_lookup(
    vols: list[mx.array], flow: mx.array, shape: tuple[int, int, int], scale: float, dtype: mx.Dtype
) -> mx.array:
    """The correlation windows `[S * P, 416]` around the pixel grid plus `flow` `[S, P, 2]` (float32).

    `vols`: per level the correlation `[S, P, h_l * w_l]` of every pixel against the frames' level map; `shape` the
    window's `(S, h, w)`.
    """
    s, h, w = shape
    tmpl = [
        ("T", vols[0].dtype),
        ("R", RADIUS),
        ("L", len(vols)),
        ("S", s),
        ("P", h * w),
        ("W", w),
        ("CO", CORR_PAD),
        ("SGS", 4),
    ]
    hl, wl = h, w
    for i in range(len(vols)):
        tmpl += [(f"H{i}", hl), (f"W{i}", wl)]
        hl, wl = hl // 2, wl // 2
    return _lookup_kernel(len(vols))(
        inputs=[*vols, mx.contiguous(flow), mx.array([scale], mx.float32)],
        template=tmpl,
        grid=(len(vols) * s * h * w * 32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(s * h * w, CORR_PAD)], output_dtypes=[dtype],
    )[0]  # fmt: skip


# a query's track: the 3 x 3 softmax-weighted (convex) upsampling of the 8x flow / visibility at the four pixels around
# it, blended bilinearly (`_sample_sparse` upstream)
_SAMPLE = metal_kernel(
    name="alltracker_sample",
    input_names=["mask", "vals", "xy"],
    output_names=["out"],
    source="""
        uint gid = thread_position_in_grid.x;
        if (gid >= K * Q) return;
        uint k = gid / Q, q = gid % Q;
        float x = xy[2 * q], y = xy[2 * q + 1];
        x = isnan(x) ? 0.0f : clamp(x, 0.0f, float(8 * W - 1));
        y = isnan(y) ? 0.0f : clamp(y, 0.0f, float(8 * H - 1));
        int x0 = int(floor(x)), y0 = int(floor(y));
        float left = float(x0 + 1) - x, right = x - float(x0), top = float(y0 + 1) - y, bottom = y - float(y0);
        float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int t = 0; t < 4; ++t) {
            int xx = min(x0 + (t & 1), 8 * W - 1), yy = min(y0 + (t >> 1), 8 * H - 1);
            int cx = xx >> 3, cy = yy >> 3;
            int sub = 8 * (yy & 7) + (xx & 7);
            const device T* m = mask + (size_t(k) * P + size_t(cy) * W + cx) * 576 + sub;
            float lg[9], top_l = -INFINITY;
            for (int i = 0; i < 9; ++i) { lg[i] = float(m[i * 64]); top_l = max(top_l, lg[i]); }
            float den = 0.0f, v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < 9; ++i) {
                float e = exp(lg[i] - top_l);
                den += e;
                int ny = cy + i / 3 - 1, nx = cx + i % 3 - 1;
                if (ny >= 0 && ny < H && nx >= 0 && nx < W) {  // unfold's zero padding
                    const device float* p = vals + (size_t(k) * P + size_t(ny) * W + nx) * 4;
                    for (int c = 0; c < 4; ++c) v[c] += e * p[c];
                }
            }
            float wt = (t & 1 ? right : left) * (t >> 1 ? bottom : top);
            res[0] += wt * (v[0] / den);
            res[1] += wt * (v[1] / den);
            res[2] += wt * (1.0f / (1.0f + exp(-v[2] / den)));
            res[3] += wt * (1.0f / (1.0f + exp(-v[3] / den)));
        }
        out[gid * 3] = res[0];
        out[gid * 3 + 1] = res[1];
        out[gid * 3 + 2] = res[2] * res[3];
    """,
)


def sample_queries(mask: mx.array, vals: mx.array, xy: mx.array, size: tuple[int, int]) -> mx.array:
    """`[K, Q, 3]` (flow x, y; visible * confident) of the points `xy` `[Q, 2]` (padded network pixels).

    `mask`: the upsampling logits `[K, P, 576]`, `vals`: `8 * [flow, visconf]` `[K, P, 4]` float32, `size`: the 1/8
    feature map's `(h, w)`.
    """
    h, w = size
    k, q = mask.shape[0], xy.shape[0]
    return _SAMPLE(
        inputs=[mx.contiguous(mask), mx.contiguous(vals), mx.contiguous(xy)],
        template=[("T", mask.dtype), ("K", k), ("Q", q), ("H", h), ("W", w), ("P", h * w)],
        grid=(k * q, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(k, q, 3)], output_dtypes=[mx.float32],
    )[0]  # fmt: skip


# --------------------------------------------------------------------------- the network


class MlxAllTracker:
    """AllTracker (ConvNeXt or tiny) from the converted arrays (`prepare`) in the run dtype `dtype`."""

    def __init__(  # noqa: PLR0913 - the card's parameters
        self, arrays: Mapping[str, mx.array], dtype: str, *, tiny: bool, height: int, width: int, iters: int
    ) -> None:
        """Wrap the converted `arrays` (run dtype `dtype`); the network works at `height x width`."""
        self.a = dict(arrays)
        self.dt = getattr(mx, dtype)
        self.ref = mx.zeros((1,), self.dt)
        self.tiny, self.nh, self.nw, self.iters = tiny, height, width, iters
        ph, pw = (-height) % 64, (-width) % 64
        self.pad = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)  # left, right, top, bottom (centred, upstream)
        self.h, self.w = (height + ph) // 8, (width + pw) // 8
        self._resize: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}
        self._mats: dict[tuple, mx.array] = {}
        self.mean = mx.array(MEAN, mx.float32)
        self.std = mx.array(STD, mx.float32)

    # ---- host tables as arrays

    def _mat(self, kind: str, out: int, n: int) -> mx.array:
        key = (kind, out, n)
        if key not in self._mats:
            m = {"bilinear": lambda: _bilinear(out, n, align=False), "aligned": lambda: _bilinear(out, n, align=True),
                 "area": lambda: _area(out, n)}[kind]()  # fmt: skip
            self._mats[key] = mx.array(m)
        return self._mats[key]

    def _apply(self, kind: str, x: mx.array, out_h: int, out_w: int) -> mx.array:
        """`x` `[N, h, w, C]` resampled to `out_h x out_w` by the host matrices (two batched matmuls, float32)."""
        n, h, w, c = x.shape
        y = self._mat(kind, out_h, h) @ x.astype(mx.float32).reshape(n, h, w * c)  # [N, oh, w * c]
        return (self._mat(kind, out_w, w) @ y.reshape(n * out_h, w, c)).reshape(n, out_h, out_w, c)

    # ---- the blocks

    def _conv(self, x: mx.array, name: str, **kw: tuple[int, int] | int) -> mx.array:
        """Convolution `name` in the dtype of its weights: a float32 island takes float32 activations (see `fp32`)."""
        w = self.a[f"{name}.w"]
        return mx.conv2d(x.astype(w.dtype), w, **kw)

    def _cn2d(self, x: mx.array, p: str) -> mx.array:
        """ConvNeXt block on `[N, h, w, C]`."""
        a = self.a
        y = ops.depthwise(x, a[f"{p}.dw.w"], a[f"{p}.dw.b"], (1, 1), (3, 3), (1, 1))
        y = ops.row_layer_norm(y, a[f"{p}.ln.g"], a[f"{p}.ln.b"], 1e-6)
        c = x.shape[-1]
        y = _gelu(mx.addmm(a[f"{p}.fc1.b"], y.reshape(-1, c), a[f"{p}.fc1.w"]))
        y = mx.addmm(a[f"{p}.fc2.b"], y, a[f"{p}.fc2.w"])
        return x + y.reshape(x.shape)

    def _cn1d(self, x: mx.array, s: int, p: int, name: str) -> mx.array:
        """Attention over the `s` frames of every pixel, `[s * p, C]` tokens frame-major."""
        a = self.a
        t = x.reshape(s, p, DIM)
        h = ops.row_layer_norm(t, None, None, 1e-6)
        qkv = mx.addmm(a[f"{name}.qkv.b"], h.reshape(-1, DIM), a[f"{name}.qkv.w"]).reshape(s, p, 3, HEADS, DIM // HEADS)
        q, k, v = (qkv[:, :, i].transpose(1, 2, 0, 3) for i in range(3))  # [p, heads, s, d]
        o = mx.softmax(q @ k.swapaxes(-1, -2), axis=-1, precise=True) @ v
        o = mx.addmm(a[f"{name}.o.b"], o.transpose(2, 0, 1, 3).reshape(s * p, DIM), a[f"{name}.o.w"]).reshape(s, p, DIM)
        x1 = t + o
        h = ops.row_layer_norm(x1, None, None, 1e-6)
        m = _gelu_tanh(mx.addmm(a[f"{name}.fc1.b"], h.reshape(-1, DIM), a[f"{name}.fc1.w"]))
        m = mx.addmm(a[f"{name}.fc2.b"], m, a[f"{name}.fc2.w"]).reshape(s, p, DIM)
        return _tail1d(t, x1, m, a[f"{name}.ls"]).reshape(s * p, DIM)

    # ---- the encoders

    def _enc_convnext(self, x: mx.array) -> mx.array:
        """`[N, H, W, 3]` normalized frames -> `[N, H/8, W/8, 256]`."""
        a = self.a
        n, hh, ww, _ = x.shape
        h, w = hh // 4, ww // 4
        x = x.reshape(n, h, 4, w, 4, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n * h * w, 48)
        x = ops.row_layer_norm(
            mx.addmm(a["enc.stem.b"], x, a["enc.stem.w"]).reshape(n, h, w, 96),
            a["enc.stem.ln.g"],
            a["enc.stem.ln.b"],
            1e-6,
        )
        for k in range(3):
            x = self._cn2d(x, f"enc.s1.{k}")
        x = ops.row_layer_norm(x, a["enc.d1.ln.g"], a["enc.d1.ln.b"], 1e-6)
        h, w = h // 2, w // 2
        x = x.reshape(n, h, 2, w, 2, 96).transpose(0, 1, 3, 2, 4, 5).reshape(n * h * w, 4 * 96)
        x = mx.addmm(a["enc.d1.b"], x, a["enc.d1.w"]).reshape(n, h, w, 192)
        for k in range(3):
            x = self._cn2d(x, f"enc.s3.{k}")
        x = ops.row_layer_norm(x, a["enc.d2.ln.g"], a["enc.d2.ln.b"], 1e-6)
        x = mx.conv2d(x, a["enc.d2.w"], padding=2, dilation=2) + a["enc.d2.b"]
        for k in range(9):
            x = self._cn2d(x, f"enc.s5.{k}")
        return mx.addmm(a["enc.dot.b"], x.reshape(n * h * w, 384), a["enc.dot.w"]).reshape(n, h, w, 2 * DIM)

    def _resblock(self, x: mx.array, name: str, stride: int) -> mx.array:
        a = self.a
        y = _inorm_relu(mx.conv2d(x, a[f"{name}.c1.w"], stride=stride, padding=1))
        y = _inorm_relu(mx.conv2d(y, a[f"{name}.c2.w"], padding=1))
        if stride == 1:
            return _res_relu(x, y)
        n, h, w, c = x.shape
        s = x[:, ::stride, ::stride].reshape(-1, c) @ a[f"{name}.ds.w"]
        return _res_relu(_inorm(s.reshape(n, (h + 1) // 2, (w + 1) // 2, -1)), y)

    def _enc_basic(self, x: mx.array) -> mx.array:
        """`[N, H, W, 3]` normalized frames -> `[N, H/8, W/8, 128]`."""
        a = self.a
        n, hh, ww, _ = x.shape
        x = _inorm_relu(mx.conv2d(x, a["enc.conv1.w"], stride=2, padding=3))
        feats = []
        for i in range(1, 5):
            for j in range(2):
                x = self._resblock(x, f"enc.l{i}.{j}", 2 if (i > 1 and j == 0) else 1)
            feats.append(
                self._apply("aligned", x, hh // 8, ww // 8)
                if x.shape[1:3] != (hh // 8, ww // 8)
                else x.astype(mx.float32)
            )
        y = mx.concatenate(feats, -1)  # float32 `[N, h, w, 416]`
        y = _inorm_relu(self._conv(y, "enc.conv2", padding=1))  # a float32 island: Winograd at 4096+ positions
        h, w = hh // 8, ww // 8
        return mx.addmm(a["enc.conv3.b"], y.astype(self.dt).reshape(n * h * w, 256), a["enc.conv3.w"]).reshape(
            n, h, w, DIM
        )

    def _prep(self, frame: mx.array, size: tuple[int, int]) -> mx.array:
        """A frame `[1, 3, H, W]` in `[0, 1]` -> the normalized, resized, padded `[1, nh + ph, nw + pw, 3]`."""
        h, w = size
        if (h, w) != (self.nh, self.nw):  # upstream's bilinear resize (no antialias) as two matrix products
            wh, ww = self._mat("bilinear", self.nh, h), self._mat("bilinear", self.nw, w)
            frame = wh @ (frame @ ww.T)
        x = frame.transpose(0, 2, 3, 1)
        left, right, top, bottom = self.pad
        x = mx.pad(x, [(0, 0), (top, bottom), (left, right), (0, 0)], mode="edge")
        return ((x - self.mean) / self.std).astype(self.dt)

    def encode(self, frame: Callable[[int], mx.array], n: int, size: tuple[int, int]) -> mx.array:
        """`[n, h/8, w/8, C]` features of the frames `frame(t)` `[1, 3, H, W]` in `[0, 1]`."""
        out = []
        for s in range(0, n, CHUNK):
            x = mx.concatenate([self._prep(frame(t), size) for t in range(s, min(n, s + CHUNK))])
            f = self._enc_basic(x) if self.tiny else self._enc_convnext(x)
            mx.eval(f)
            out.append(f)
        return mx.concatenate(out)

    # ---- one window

    def _pyramid(self, fmaps: mx.array) -> list[mx.array]:
        """The window's features at `LEVELS` scales (area pooling by 2), in the run dtype."""
        levels = [fmaps]
        for _ in range(LEVELS - 1):
            _, h, w, _ = levels[-1].shape
            if h // 2 < 1 or w // 2 < 1:
                msg = f"alltracker: a {self.h}x{self.w} feature map is too small for {LEVELS} correlation levels"
                raise ValueError(msg)
            levels.append(self._apply("area", levels[-1], h // 2, w // 2).astype(self.dt))
        return levels

    def _window(
        self, anchor: mx.array, fmaps: mx.array, flow: mx.array, vis: mx.array, keep: int
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Refine the flow and visibility logits `[S, P, 2]` of `fmaps` `[S, h, w, C]` against `anchor` `[P, C]`.

        Returns the new states and the upsampling logits `[keep, P, 576]` of the last step.
        """
        a, dt = self.a, self.dt
        s, h, w, c = fmaps.shape
        p = h * w
        if s not in (WINDOW, 1):
            msg = f"alltracker: a window of {s} frames"
            raise ValueError(msg)
        # the correlation of every anchor pixel with every pixel of the window's frames, per pyramid level
        vols = [anchor[None] @ f.reshape(s, -1, c).swapaxes(1, 2) for f in self._pyramid(fmaps)]
        mx.eval(vols)
        scale = c**-0.5
        flowfeat = mx.broadcast_to(anchor[None, :, :DIM], (s, p, DIM)).reshape(s * p, DIM)
        ctx = anchor[None, :, :DIM] if self.tiny else anchor[None, :, DIM:]
        temb = a["time"].astype(dt)[:s] if s == WINDOW else a["time"].astype(dt)[1:2]
        ctx = mx.addmm(a["ub.cmp.b"].astype(dt), (ctx + temb[:, None]).reshape(s * p, DIM), a["ub.cmp.wc"])
        for _ in range(self.iters):
            corr = corr_lookup(vols, flow, (s, h, w), scale, dt)
            cor = _relu(mx.addmm(a["ub.c1.b"], corr, a["ub.c1.w"])).reshape(s, h, w, -1)
            cor = _bias_relu(self._conv(cor, "ub.c2", padding=1), a["ub.c2.b"])
            flo = _bias_relu(self._conv(flow.reshape(s, h, w, 2), "ub.f1", padding=2), a["ub.f1.b"])
            flo = _bias_relu(self._conv(flo, "ub.f2", padding=1), a["ub.f2.b"])
            wm = a["ub.mot.w"].dtype
            mot = self._conv(mx.concatenate([cor.astype(wm), flo.astype(wm)], -1), "ub.mot", padding=1)
            mot = _bias_relu_as(mot, a["ub.mot.b"], self.ref)
            x = mx.addmm(ctx, flowfeat, a["ub.cmp.wa"])
            x = mx.addmm(x, mot.reshape(s * p, DIM), a["ub.cmp.wm"])
            x = _flow_terms(x, flow.reshape(s * p, 2), vis.reshape(s * p, 2), a["ub.cmp.wf"], a["ub.cmp.wv"])
            for k in range(BLOCKS):
                x = self._cn1d(x, s, p, f"ub.a{k}")
                x = self._cn2d(x.reshape(s, h, w, DIM), f"ub.s{k}").reshape(s * p, DIM)
            flowfeat = mx.addmm(a["ub.final.b"], x, a["ub.final.w"])
            hd = _bias_relu(self._conv(flowfeat.reshape(s, h, w, DIM), "hd.1", padding=1), a["hd.1.b"])
            d = self._conv(hd, "hd.2", padding=1) + a["hd.2.b"]
            flow, vis = _heads_update(flow, vis, d.reshape(s, p, 4))
            mx.async_eval(flow, vis, flowfeat)
        m = _bias_relu_as(
            self._conv(flowfeat[: keep * p].reshape(keep, h, w, DIM), "up.1", padding=1),
            a["up.1.b"],
            self.ref,
        )
        mask = mx.addmm(a["up.2.b"], m.reshape(keep * p, 2 * DIM), a["up.2.w"])
        return flow, vis, mask.reshape(keep, p, 576)

    def _sample(self, flow: mx.array, vis: mx.array, mask: mx.array, pts: mx.array) -> tuple[mx.array, mx.array]:
        """Tracks `[K, Q, 2]` and visibility * confidence `[K, Q]` of `pts` `[Q, 2]` (unpadded network pixels)."""
        left, _, top, _ = self.pad
        k = mask.shape[0]
        vals = 8 * mx.concatenate([flow[:k], vis[:k]], -1)  # [K, P, 4] float32
        xy = pts + mx.array([left, top], mx.float32)
        outs = [
            sample_queries(mask, vals, xy[i : i + SAMPLE_CHUNK], (self.h, self.w))
            for i in range(0, xy.shape[0], SAMPLE_CHUNK)
        ]
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, 1)
        return pts[None] + out[..., :2], out[..., 2]

    def _direction(self, fmaps: mx.array, pts: mx.array, *, reverse: bool = False) -> tuple[mx.array, mx.array]:
        """Tracks `[n, K, 2]` and visibility `[n, K]` in traversal order, anchored at the first or last frame."""
        n, h, w, c = fmaps.shape
        p = h * w
        if n == 1:
            return pts[None], mx.ones((1, pts.shape[0]), mx.float32)
        anchor = (fmaps[-1] if reverse else fmaps[0]).reshape(p, c)
        zeros = mx.zeros((1, p, 2), mx.float32)
        if n == 2:  # noqa: PLR2004 - upstream's two-frame flow: one window of one frame
            adjacent = fmaps[:1] if reverse else fmaps[1:]
            f8, v8, mask = self._window(anchor, adjacent, zeros, zeros, 1)
            tr, vi = self._sample(f8, v8, mask, pts)
            mx.eval(tr, vi)
            return mx.concatenate([pts[None], tr]), mx.concatenate([mx.ones((1, pts.shape[0]), mx.float32), vi])
        starts = list(range(0, n - WINDOW, STRIDE)) or [0]
        if starts[-1] + WINDOW < n:
            starts.append(starts[-1] + STRIDE)
        flow = mx.broadcast_to(zeros, (WINDOW, p, 2))
        vis = flow
        tracks, visible = [], []
        for i, s0 in enumerate(starts):
            stop = min(s0 + WINDOW, n)
            window = fmaps[n - stop : n - s0][::-1] if reverse else fmaps[s0:stop]
            if (pad := WINDOW - window.shape[0]) > 0:
                window = mx.concatenate([window, mx.broadcast_to(window[-1:], (pad, h, w, c))])
            another = i + 1 < len(starts)
            keep = min(STRIDE if another else WINDOW, n - s0)  # later windows overwrite the rest
            f8, v8, mask = self._window(anchor, window, flow, vis, keep)
            tr, vi = self._sample(f8, v8, mask, pts)
            if another:  # keep the overlap, seed the incoming frames from the last visited one
                flow = mx.concatenate([f8[STRIDE:], mx.broadcast_to(f8[-1:], (STRIDE, p, 2))])
                vis = mx.concatenate([v8[STRIDE:], mx.broadcast_to(v8[-1:], (STRIDE, p, 2))])
                mx.eval(tr, vi, flow, vis)
            else:
                mx.eval(tr, vi)
            tracks.append(tr)
            visible.append(vi)
        return mx.concatenate(tracks), mx.concatenate(visible)

    # ---- the offline pass

    def __call__(
        self, frame: Callable[[int], mx.array], n: int, size: tuple[int, int], queries: np.ndarray
    ) -> tuple[mx.array, mx.array]:
        """Tracks `[n, Q, 2]` `(x, y)` in input pixels and visibility `[n, Q]` of `queries` `[Q, 3]` `(t, x, y)`."""
        h, w = size
        fmaps = self.encode(frame, n, size)
        xy = (queries[:, 1:] + np.float32(0.5)) * np.array([self.nw / w, self.nh / h], np.float32) - np.float32(0.5)
        pts = mx.array(xy.astype(np.float32))
        t0s = queries[:, 0].astype(np.int64)
        groups = np.unique(t0s)
        tracks, vis, order = [], [], []
        for t0 in groups.tolist():
            sel = np.nonzero(t0s == t0)[0]
            order.append(sel)
            g = pts[mx.array(sel)] if len(groups) > 1 else pts
            tr, vi = self._direction(fmaps[t0:], g)
            if t0 > 0:
                tb, vb = self._direction(fmaps[: t0 + 1], g, reverse=True)
                tr, vi = mx.concatenate([tb[1:][::-1], tr]), mx.concatenate([vb[1:][::-1], vi])
            tracks.append(tr)
            vis.append(vi)
        if len(groups) > 1:
            inv = mx.array(np.argsort(np.concatenate(order)))
            tr, vi = mx.take(mx.concatenate(tracks, 1), inv, axis=1), mx.take(mx.concatenate(vis, 1), inv, axis=1)
        else:
            tr, vi = tracks[0], vis[0]
        tr = (tr + 0.5) * mx.array([w / self.nw, h / self.nh], mx.float32) - 0.5
        return tr, mx.clip(vi, 0, 1) ** VIS_POWER
