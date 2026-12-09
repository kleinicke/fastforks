"""LocoTrack in MLX operations, channels last, no exported graph.

The ResNet backbone (TF-"SAME" convolutions, instance norms), the unit-normalised features at three resolutions, the
two cost volumes of the initialisation with the occlusion head, and the four refinements (`net/locotrack.py`) at
256 x 256: the 7 x 7 neighbourhood of every track point correlated with the 7 x 7 support of its query (a 4D
correlation, encoded by `CMDTop`'s small convolutions in both directions), then the ALiBi transformer over the frames
of each track.

The frames are encoded `frame_chunk` at a time (each chunk evaluated before the next), the queries run `query_chunk` at
a time against the shared feature grids; their supports are sampled per chunk. Time is the leading axis of every
per-track array while the points are sampled and correlated (`[T, Q, ...]`), the mixer runs on `[Q, T, C]`. The
points, the logits, the cost volumes, the correlations and the mixer's residual stream are float32 whatever the run
dtype, as are the instance-norm and group-norm statistics and the last two backbone groups (`FP32_FROM`; locotrack-s
float16 needs them to keep the track error at the graph arm's level, the golden's p99 is 0.023 without).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import attention, mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm, channel_stats, grid_sample
from fastforks.shared import mlx_resize

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


LAYOUT = "locotrack-v1"
SOURCES = (Path(__file__),)

SIZE = 256  # the network's resolution
HIRES, LOWRES = 128, 256  # channels of the stride-4 and stride-8 features
PIPS_ITERS = 4
TEMPERATURE = 20.0  # the cost volume's softmax
THRESHOLD = 5.0  # the soft-argmax window radius (cells)
SUPPORT = 7  # 7 x 7 local neighbourhoods
POSENC_DEGREES = 10
GN_GROUP = 16  # channels per group of CMDTop's group norms
GROUPS = ((64, 64, 1), (64, HIRES, 2), (HIRES, 256, 2), (256, LOWRES, 1))  # (in, out, stride) of the block groups
FP32_FROM = 2  # the backbone groups from this one on run float32 (the 32 x 32 maps, cheap)
LAYERS = 3  # transformer layers
# mixer width -> (heads, CMDTop kernels, strides)
SIZES = {256: (4, (5, 2), (4, 2)), 384: (6, (3, 3, 2), (2, 2, 2))}


def fp32(k: str) -> bool:
    """Arrays kept float32 whatever the run dtype.

    The initialisation head (cost conv, occlusion linear), the norm parameters, the CMDTop biases and the backbone
    groups from `FP32_FROM` on.
    """
    return k.startswith(("cost.", "occ.", *(f"g{i}." for i in range(FP32_FROM, len(GROUPS))))) or any(
        s in k for s in (".bn_", ".gn", ".cb", ".ln")
    )


# --------------------------------------------------------------------------- conversion


class _Converter:
    """The checkpoint's tensors in float64 numpy, each read once; `put` stores float32 arrays."""

    def __init__(self, state: Mapping[str, np.ndarray]) -> None:
        self.state = state
        self.used: set[str] = set()
        self.out: dict[str, mx.array] = {}

    def take(self, k: str) -> np.ndarray:
        self.used.add(k)
        return np.asarray(self.state[k], np.float64)

    def put(self, k: str, a: np.ndarray) -> None:
        self.out[k] = mx.array(np.ascontiguousarray(a, dtype=np.float32))

    def conv(self, name: str, src: str, *, bias: str | None = None) -> None:
        """A convolution `[O, I, kh, kw]` as `[O, kh, kw, I]` (+ the bias under `name.<bias>`)."""
        self.put(f"{name}.w", self.take(f"{src}.weight").transpose(0, 2, 3, 1))
        if bias:
            self.put(f"{name}.{bias}", self.take(f"{src}.bias"))

    def linear(self, name: str, src: str) -> None:
        """A Linear `[out, in]` as `[in, out]` (+ the bias)."""
        self.put(f"{name}.w", self.take(f"{src}.weight").T)
        self.put(f"{name}.b", self.take(f"{src}.bias"))

    def norm(self, name: str, src: str, *, bias: bool = True) -> None:
        self.put(f"{name}.g", self.take(f"{src}.weight"))
        if bias:
            self.put(f"{name}.b", self.take(f"{src}.bias"))

    def backbone(self) -> None:
        r = "resnet_torch"
        self.conv("stem", f"{r}.initial_conv")
        for i in range(len(GROUPS)):
            for j in range(2):
                b, k = f"{r}.block_groups.{i}.blocks.{j}", f"g{i}.{j}"
                if j == 0:
                    self.conv(f"{k}.proj", f"{b}.proj_conv")
                self.norm(f"{k}.bn_0", f"{b}.bn_0")
                self.norm(f"{k}.bn_1", f"{b}.bn_1")
                self.conv(f"{k}.c0", f"{b}.conv_0")
                self.conv(f"{k}.c1", f"{b}.conv_1")

    def heads(self, n_cmd: int) -> None:
        self.conv("cost", "cost_conv", bias="b")  # [1, 3, 3, 2]
        self.linear("occ", "occ_linear")
        for i in range(3):
            for j in range(n_cmd):
                p = f"cmdtop.{i}.conv.{j}"
                self.conv(f"cmd.{i}.{j}", f"{p}.0", bias="cb")
                self.norm(f"cmd.{i}.{j}.gn", f"{p}.1")

    def mixer(self) -> None:
        m = "torch_pips_mixer"
        self.linear("mix.in", f"{m}.input_proj")
        self.put("mix.out.w", self.take(f"{m}.output_proj.weight")[:4].T)  # only the first four outputs are used
        self.put("mix.out.b", self.take(f"{m}.output_proj.bias")[:4])
        self.used.update((f"{m}.output_proj.weight", f"{m}.output_proj.bias"))
        self.norm("mix.ln", f"{m}.transformer.ln_out")
        for k in range(LAYERS):
            b, o = f"{m}.transformer.layers.{k}", f"mix.{k}"
            a = [f"{b}.attn.{n}_proj" for n in ("query", "key", "value")]
            self.put(f"{o}.qkv.w", np.concatenate([self.take(f"{s}.weight").T for s in a], 1))
            self.put(f"{o}.qkv.b", np.concatenate([self.take(f"{s}.bias") for s in a]))
            self.linear(f"{o}.proj", f"{b}.attn.final_proj")
            self.norm(f"{o}.ln1", f"{b}.layer_norm1")
            self.norm(f"{o}.ln2", f"{b}.layer_norm2")
            self.linear(f"{o}.up", f"{b}.dense.0")
            self.linear(f"{o}.down", f"{b}.dense.2")


def prepare(state: Mapping[str, Any]) -> dict[str, mx.array]:
    """The checkpoint (torch tensors) -> float32 arrays: convolutions OHWI, linear weights `[in, out]`, fused q/k/v."""
    c = _Converter(state)
    dim = state["torch_pips_mixer.input_proj.weight"].shape[0]
    c.backbone()
    c.heads(len(SIZES[dim][1]))
    c.mixer()
    left = {k for k in state if not k.endswith("num_batches_tracked")} - c.used
    if left:
        msg = f"locotrack: checkpoint tensors not converted: {sorted(left)[:5]}"
        raise ValueError(msg)
    return c.out


# --------------------------------------------------------------------------- operations


def _same_pad(n: int, k: int, s: int) -> tuple[int, int]:
    """TensorFlow's "SAME" padding of a length-`n` axis: the extra pixel goes right / bottom."""
    p = max((-(-n // s) - 1) * s + k - n, 0)
    return p // 2, p - p // 2


def _conv(x: mx.array, w: mx.array, stride: int = 1) -> mx.array:
    """An NHWC `Conv2dSamePadding` (no bias)."""
    k = w.shape[1]
    ph, pw = _same_pad(x.shape[1], k, stride), _same_pad(x.shape[2], k, stride)
    if ph[0] == ph[1] and pw[0] == pw[1]:
        return mx.conv2d(x, w, stride=stride, padding=(ph[0], pw[0]))
    return mx.conv2d(mx.pad(x, [(0, 0), ph, pw, (0, 0)]), w, stride=stride)


@mx.compile
def _gelu(y: mx.array) -> mx.array:
    """Exact GELU, computed in float32."""
    x = y.astype(mx.float32)
    return (0.5 * x * (1 + mx.erf(x * 0.7071067811865476))).astype(y.dtype)


@mx.compile
def _norm_apply(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array:
    return (x.astype(mx.float32) * scale + shift).astype(x.dtype)


@mx.compile
def _norm_apply_relu(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array:
    return mx.maximum(x.astype(mx.float32) * scale + shift, 0).astype(x.dtype)


def _instance_norm(x: mx.array, g: mx.array, b: mx.array, *, relu: bool) -> mx.array:
    """`nn.InstanceNorm2d(affine=True)` (eps 1e-5) of an NHWC map, float32 statistics, the ReLU fused."""
    n, h, w, c = x.shape
    stats = [channel_stats(x[i].reshape(h * w, c)) for i in range(n)]
    mean = mx.stack([s[0] for s in stats])  # [N, C]
    scale = mx.rsqrt(mx.stack([s[1] for s in stats]) + 1e-5) * g
    shift = b - mean * scale
    scale, shift = scale.reshape(n, 1, 1, c), shift.reshape(n, 1, 1, c)
    return (_norm_apply_relu if relu else _norm_apply)(x, scale, shift)


@mx.compile
def _unit(x: mx.array) -> mx.array:
    """Features divided by their channel norm (float32)."""
    x = x.astype(mx.float32)
    return x * mx.rsqrt(mx.maximum(mx.sum(x * x, -1, keepdims=True), 1e-12))


@mx.compile
def _gn_relu(y: mx.array, bias: mx.array, g: mx.array, b: mx.array) -> mx.array:
    """The conv bias, `nn.GroupNorm(c // 16, c)` (eps 1e-5, float32 statistics) and the ReLU of an NHWC map."""
    n, h, w, c = y.shape
    z = (y.astype(mx.float32) + bias).reshape(n, h * w, c // GN_GROUP, GN_GROUP)
    # the means as MLX computes them (sum times 1 / count), the factor an array: a scalar is written into the fused
    # kernel's source (one Metal library per map size, each about 0.25 s of a first-ever call)
    inv = mx.full((c // GN_GROUP, 1), 1.0 / (h * w * GN_GROUP), mx.float32)
    d = z - z.sum((1, 3), keepdims=True) * inv
    z = d * mx.rsqrt((d * d).sum((1, 3), keepdims=True) * inv + 1e-5)
    return mx.maximum(z.reshape(n, h, w, c) * g + b, 0).astype(y.dtype)


@mx.compile
def _cost_stage(low: mx.array, high: mx.array, w: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
    """The cost volumes' small head: `[N, 32, 32]` and `[N, 64, 64]` costs (float32) -> position map and occ inputs.

    The low cost is upsampled 2x (bilinear, `align_corners=False`), stacked with the high one, and `cost_conv` (3 x 3,
    2 -> 1, "SAME", `w` `[3, 3, 2]`) gives the position logits `[N, 64, 64]`. The second output `[N, 6]` is the mean,
    max and min of each of the two channels, in `occ_linear`'s order.
    """
    n, h, wd = low.shape
    p = mx.pad(low, [(0, 0), (1, 1), (0, 0)], mode="edge")
    cur = p[:, 1:-1]
    rows = mx.stack([0.75 * cur + 0.25 * p[:, :-2], 0.75 * cur + 0.25 * p[:, 2:]], 2).reshape(n, 2 * h, wd)
    p = mx.pad(rows, [(0, 0), (0, 0), (1, 1)], mode="edge")
    cur = p[:, :, 1:-1]
    up = mx.stack([0.75 * cur + 0.25 * p[:, :, :-2], 0.75 * cur + 0.25 * p[:, :, 2:]], 3).reshape(n, 2 * h, 2 * wd)
    pos = b
    for c, src in enumerate((up, high)):
        s = mx.pad(src, [(0, 0), (1, 1), (1, 1)])
        for dy in range(3):
            for dx in range(3):
                pos = pos + w[dy, dx, c] * s[:, dy : dy + 2 * h, dx : dx + 2 * wd]
    stats = mx.stack(
        [
            up.mean((1, 2)),
            high.mean((1, 2)),
            up.max((1, 2)),
            high.max((1, 2)),
            up.min((1, 2)),
            high.min((1, 2)),
        ],
        -1,
    )
    return pos, stats


@mx.compile
def _soft_argmax(pos: mx.array) -> mx.array:
    """`(x, y)` `[T, Q, 2]` in grid cells (centres at +0.5) of `pos` `[T, Q, H, W]`: `soft_argmax` of its softmax."""
    t, q, h, w = pos.shape
    flat = pos.reshape(t, q, h * w)
    idx = mx.argmax(flat, -1)
    ys = mx.arange(h, dtype=mx.float32) + 0.5
    xs = mx.arange(w, dtype=mx.float32) + 0.5
    py = (idx // w).astype(mx.float32)[..., None, None] + 0.5
    px = (idx % w).astype(mx.float32)[..., None, None] + 0.5
    heat = mx.exp((pos - mx.max(flat, -1)[..., None, None]) * TEMPERATURE)
    near = (xs - px) ** 2 + (ys[:, None] - py) ** 2 < THRESHOLD**2
    weight = mx.where(near, heat, 0)
    total = mx.maximum(weight.sum((2, 3)), 1e-30)
    return mx.stack([(weight * xs).sum((2, 3)) / total, (weight * ys[:, None]).sum((2, 3)) / total], -1)


@mx.compile
def _posenc(points: mx.array) -> mx.array:
    """The position encoding `[T, Q, 84]` of the neighbour differences of the points `[T, Q, 2]` (as upstream)."""
    zero = mx.zeros_like(points[:1])
    fwd = mx.concatenate([points[:-1] - points[1:], zero])  # a point minus its successor, 0 at the end
    bwd = mx.concatenate([zero, points[1:] - points[:-1]])
    x = mx.concatenate([fwd, bwd], -1) / SIZE  # [T, Q, 4]
    scales = 2.0 ** mx.arange(POSENC_DEGREES, dtype=mx.float32)
    xb = (x[..., None, :] * scales[:, None]).reshape(*x.shape[:-1], -1)
    return mx.concatenate([x, mx.sin(mx.concatenate([xb, xb + 0.5 * math.pi], -1))], -1)


def _taps(c: mx.array, size: int) -> tuple[mx.array, mx.array, mx.array]:
    """Border-clamped linear taps of the continuous index `c` into `size` samples: (index 0, index 1, weight 1)."""
    c = mx.clip(c, 0, size - 1)
    i0 = mx.floor(c)
    return i0.astype(mx.int32), mx.minimum(i0 + 1, size - 1).astype(mx.int32), c - i0


def _supports(grid: mx.array, q: mx.array, offsets: mx.array) -> mx.array:
    """`map_coordinates_3d`: trilinear samples `[Q, 49, C]` of `grid` `[T, H, W, C]` around `q` `(t, y, x)` (256 px).

    The 7 x 7 offsets (in grid cells) are added after the scaling to the grid; the time axis clamps at both ends.
    """
    t, h, w, c = grid.shape
    n = q.shape[0]
    ct = mx.broadcast_to(q[:, :1], (n, SUPPORT**2))
    cy = q[:, 1:2] * (h / SIZE) + offsets[:, 0] - 0.5
    cx = q[:, 2:] * (w / SIZE) + offsets[:, 1] - 0.5
    flat = grid.reshape(t * h * w, c)
    out = mx.zeros((n, SUPPORT**2, c), mx.float32)
    (t0, t1, at), (y0, y1, ay), (x0, x1, ax) = _taps(ct, t), _taps(cy, h), _taps(cx, w)
    for dt in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                ti, yi, xi = (t1 if dt else t0), (y1 if dy else y0), (x1 if dx else x0)
                wgt = (at if dt else 1 - at) * (ay if dy else 1 - ay) * (ax if dx else 1 - ax)
                out = out + mx.take(flat, (ti * h + yi) * w + xi, axis=0).astype(mx.float32) * wgt[..., None]
    return out


def _alibi(heads: int, t: int) -> mx.array:
    """`[heads, t, t]`: half the heads attend to past frames, half to future ones, with ALiBi distance slopes."""
    half = heads // 2
    base = 24 ** (1 / half)
    slope = np.array([1 / base ** (i + 1) for i in range(half)], np.float32)[:, None, None]
    ar = np.arange(t)
    rel = (ar[None, :] - ar[:, None]).astype(np.float32)  # [query, key]: key - query
    neg = np.full((t, t), -np.inf, np.float32)
    fwd = slope * np.tril(rel) + np.triu(neg, 1)
    bwd = slope * np.triu(-rel) + np.tril(neg, -1)
    return mx.array(np.concatenate([fwd, bwd]))


# --------------------------------------------------------------------------- the network


class MlxLocoTrack:
    """LocoTrack-B / -S from the converted arrays (`prepare`) in the run dtype `dtype`."""

    def __init__(
        self, arrays: Mapping[str, mx.array], dtype: str, *, frame_chunk: int = 16, query_chunk: int = 64
    ) -> None:
        """Wrap the converted `arrays` (run dtype `dtype`); `frame_chunk` frames and `query_chunk` queries at a time."""
        self.a = dict(arrays)
        self.dt = getattr(mx, dtype)
        self.dim = self.a["mix.in.w"].shape[1]
        self.heads, _, self.strides = SIZES[self.dim]
        self.n_cmd = len(self.strides)
        self.frame_chunk, self.query_chunk = frame_chunk, query_chunk
        r = np.arange(-(SUPPORT // 2), SUPPORT // 2 + 1, dtype=np.float32)
        self.offsets = mx.array(np.stack(np.meshgrid(r, r, indexing="ij"), -1).reshape(-1, 2))  # (dy, dx), row-major
        self._bias: dict[int, mx.array] = {}

    # ---- backbone

    def _block(self, x: mx.array, k: str, stride: int, *, proj: bool) -> mx.array:
        a = self.a
        h = _instance_norm(x, a[f"{k}.bn_0.g"], a[f"{k}.bn_0.b"], relu=True)
        shortcut = _conv(h, a[f"{k}.proj.w"], stride) if proj else x
        h = _conv(h, a[f"{k}.c0.w"], stride)
        h = _instance_norm(h, a[f"{k}.bn_1.g"], a[f"{k}.bn_1.b"], relu=True)
        return _conv(h, a[f"{k}.c1.w"]) + shortcut

    def frame_features(self, video: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Unit-normalised (hires, lowres, highest) NHWC features of frames `[N, 256, 256, 3]` in `[-1, 1]`."""
        x = _conv(video.astype(self.dt), self.a["stem.w"], 2)
        outs = []
        for i, (_, _, stride) in enumerate(GROUPS):
            if i == FP32_FROM:
                x = x.astype(mx.float32)
            for j in range(2):
                x = self._block(x, f"g{i}.{j}", stride if j == 0 else 1, proj=j == 0)
            mx.eval(x)  # the group's activations free before the next one's
            outs.append(x)
        return _unit(outs[1]), _unit(outs[3]), _unit(outs[0])

    # ---- the cost volumes

    def _initial(
        self, grids: tuple[mx.array, mx.array, mx.array], centre: tuple[mx.array, mx.array], q: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Points `[T, Q, 2]` `(x, y)` (256 raster), occlusion and uncertainty logits `[T, Q]` of the queries."""
        a = self.a
        hires, lowres, _ = grids
        t, h, w, _ = hires.shape
        n = q.shape[0]
        low = mx.matmul(centre[1][None], lowres.reshape(t, -1, lowres.shape[-1]).swapaxes(1, 2))  # [T, Q, 32 * 32]
        high = mx.matmul(centre[0][None], hires.reshape(t, h * w, -1).swapaxes(1, 2))  # [T, Q, 64 * 64]
        pos, stats = _cost_stage(
            low.reshape(t * n, h // 2, w // 2), high.reshape(t * n, h, w), a["cost.w"][0, ..., :], a["cost.b"][0]
        )
        points = _soft_argmax(pos.reshape(t, n, h, w)) * mx.array([SIZE / w, SIZE / h], mx.float32)
        is_query = mx.round(q[:, 0])[None, :] == mx.arange(t, dtype=mx.float32)[:, None]  # [T, Q]
        points = mx.where(is_query[..., None], q[None, :, 1:][..., ::-1], points)
        occ = (stats @ a["occ.w"] + a["occ.b"]).reshape(t, n, 2)
        return points, occ[..., 0], occ[..., 1]

    # ---- the refinement

    def _cmd(self, i: int, x: mx.array) -> mx.array:
        """`CMDTop`'s convolutions over `[B, 7, 7, 49]` (one direction), spatially averaged: `[B, C]` float32."""
        a = self.a
        x = x.astype(self.dt)
        for j in range(self.n_cmd):
            p = f"cmd.{i}.{j}"
            x = _conv(x, a[f"{p}.w"], self.strides[j])
            x = _gn_relu(x, a[f"{p}.cb"], a[f"{p}.gn.g"], a[f"{p}.gn.b"])
        return x.astype(mx.float32).mean((1, 2))

    def _attention(self, h: mx.array, k: int) -> mx.array:
        a, p = self.a, f"mix.{k}"
        n, t, c = h.shape
        qkv = mx.addmm(a[f"{p}.qkv.b"], h.reshape(n * t, c), a[f"{p}.qkv.w"])
        q, kk, v = (z.reshape(n, t, self.heads, -1).transpose(0, 2, 1, 3) for z in mx.split(qkv, 3, -1))
        y = attention(q, kk, v, scale=(c // self.heads) ** -0.5, mask=self._bias_for(t))
        return mx.addmm(a[f"{p}.proj.b"], y.transpose(0, 2, 1, 3).reshape(n * t, c), a[f"{p}.proj.w"])

    def _bias_for(self, t: int) -> mx.array:
        if t not in self._bias:
            self._bias[t] = _alibi(self.heads, t).astype(self.dt)
        return self._bias[t]

    def _mixer(self, x: mx.array) -> mx.array:
        """`PIPSTransformer`: `[Q, T, 854]` float32 -> the updates `[Q, T, 4]` float32."""
        a = self.a
        n, t, c = x.shape
        h = mx.addmm(a["mix.in.b"], x.astype(self.dt).reshape(n * t, c), a["mix.in.w"]).astype(mx.float32)
        h = h.reshape(n, t, -1)
        for k in range(LAYERS):
            p = f"mix.{k}"
            y = auto_layer_norm(h, a[f"{p}.ln1.g"], a[f"{p}.ln1.b"], 1e-5).astype(self.dt)
            h = h + self._attention(y, k).astype(mx.float32).reshape(n, t, -1)
            y = auto_layer_norm(h, a[f"{p}.ln2.g"], a[f"{p}.ln2.b"], 1e-5).astype(self.dt).reshape(n * t, -1)
            y = _gelu(mx.addmm(a[f"{p}.up.b"], y, a[f"{p}.up.w"]))
            h = h + mx.addmm(a[f"{p}.down.b"], y, a[f"{p}.down.w"]).astype(mx.float32).reshape(n, t, -1)
        h = auto_layer_norm(h, a["mix.ln.g"], a["mix.ln.b"], 1e-5).astype(self.dt)
        return mx.addmm(a["mix.out.b"], h.reshape(n * t, -1), a["mix.out.w"]).astype(mx.float32).reshape(n, t, -1)

    def _refine(
        self,
        supports: list[mx.array],
        grids: tuple[mx.array, mx.array, mx.array],
        state: tuple[mx.array, mx.array, mx.array],
    ) -> tuple[mx.array, mx.array, mx.array]:
        """One refinement: 4D correlations around the points, the mixer's update of points and logits."""
        points, occ, expd = state
        t, n = occ.shape
        corrs = []
        for i, (support, grid) in enumerate(zip(supports, grids, strict=True)):
            _, h, w, _ = grid.shape
            y = points[..., 1:] * (h / SIZE) + self.offsets[:, 0]  # [T, Q, 49]
            x = points[..., :1] * (w / SIZE) + self.offsets[:, 1]
            norm = mx.stack([2 * (x / w) - 1, 2 * (y / h) - 1], -1)
            nb = grid_sample(grid, norm, align_corners=False, border=False)  # [T, Q, 49, C]: the target neighbourhood
            corr = nb.astype(mx.float32) @ support.swapaxes(-1, -2)  # [T, Q, 49 (target), 49 (query support)]
            corrs.append(self._cmd(i, corr.reshape(t * n, SUPPORT, SUPPORT, -1)).reshape(t, n, -1))
            corrs.append(self._cmd(i, corr.swapaxes(-1, -2).reshape(t * n, SUPPORT, SUPPORT, -1)).reshape(t, n, -1))
        x = mx.concatenate([occ[..., None], expd[..., None], *corrs, _posenc(points)], -1)  # [T, Q, 854]
        res = self._mixer(x.swapaxes(0, 1)).swapaxes(0, 1)
        return points + res[..., :2], occ + res[..., 2], expd + res[..., 3]

    # ---- the offline pass

    def encode(self, frame: Callable[[int], mx.array], n: int) -> tuple[mx.array, mx.array, mx.array]:
        """Features `[T, 64, 64, 128]`, `[T, 32, 32, 256]`, `[T, 128, 128, 64]` of the `n` frames `frame(t)`."""
        chunks: tuple[list[mx.array], ...] = ([], [], [])
        for s in range(0, n, self.frame_chunk):
            clip = []
            for t in range(s, min(n, s + self.frame_chunk)):
                x = frame(t)
                if x.shape[-2:] != (SIZE, SIZE):
                    x = mlx_resize.antialias(x, (SIZE, SIZE), "bilinear")
                clip.append(x.transpose(0, 2, 3, 1) * 2 - 1)
            feats = self.frame_features(mx.concatenate(clip))
            mx.eval(*feats)
            for c, f in zip(chunks, feats, strict=True):
                c.append(f)
        out = []
        for c in chunks:
            joined = mx.concatenate(c)
            mx.eval(joined)
            c.clear()  # the per-chunk copies
            out.append(joined)
        return out[0], out[1], out[2]

    def track(self, grids: tuple[mx.array, mx.array, mx.array], q: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Points `[T, Q, 2]` `(x, y)` (256 px), occlusion and uncertainty logits `[T, Q]` of queries `(t, y, x)`."""
        out = []
        for s in range(0, q.shape[0], self.query_chunk):
            qc = q[s : s + self.query_chunk]
            supports = [_supports(g, qc, self.offsets) for g in grids]
            centre = (supports[0][:, SUPPORT**2 // 2], supports[1][:, SUPPORT**2 // 2])
            state = self._initial(grids, centre, qc)
            mx.eval(*state, *supports)
            for _ in range(PIPS_ITERS):
                state = self._refine(supports, grids, state)
                mx.eval(*state)
            out.append(state)
        return tuple(mx.concatenate([o[i] for o in out], 1) for i in range(3))

    def __call__(
        self, frame: Callable[[int], mx.array], n: int, size: tuple[int, int], queries: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Tracks `[T, Q, 2]` `(x, y)` in input pixels and visibility `[T, Q]` of `queries` `[Q, 3]` `(t, x, y)`."""
        h, w = size
        scale = mx.array([SIZE / w, SIZE / h], mx.float32)
        grids = self.encode(frame, n)
        q = mx.concatenate([queries[:, :1], ((queries[:, 1:] + 0.5) * scale)[:, ::-1]], 1)
        points, occ, expd = self.track(grids, q)
        visibility = (1 - mx.sigmoid(occ)) * (1 - mx.sigmoid(expd))
        return points / scale - 0.5, visibility
