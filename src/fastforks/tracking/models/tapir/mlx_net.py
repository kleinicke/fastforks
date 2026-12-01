"""TAPIR / BootsTAPIR in MLX operations, channels last, no exported graph.

The ResNet backbone with instance norms, BootsTAPIR's five extra conv blocks, the unit-normalised features, the
cost-volume initialisation with the occlusion head and the four PIPs refinements with the 12-block MLP mixer
(`net/tapir.py`) at 256 x 256.

The frames are encoded `frame_chunk` at a time (each chunk evaluated before the next, so only one chunk's activations
are alive), the queries run `query_chunk` at a time against the shared feature pyramid. Time is the leading axis of
every per-track array (`[T, Q, ...]`), so the mixer's temporal convolutions need no transposes. The mixer's residual
stream, the points and the logits are float32; the instance-norm statistics are float32 whatever the run dtype.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx
from fastforks._core.np_checkpoint import f64
from fastforks.kernels.graph_mlx.ops import auto_layer_norm, channel_stats, grid_sample
from fastforks.shared import mlx_resize

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

LAYOUT = "tapir-v1"
SOURCES = (Path(__file__),)

SIZE = 256  # the network's resolution
HIRES, LOWRES = 128, 256  # channels of the stride-4 and stride-8 features
PIPS_ITERS = 4
TEMPERATURE = 20.0  # the cost volume's softmax
THRESHOLD = 5.0  # the soft-argmax window radius (cells)
GROUPS = ((64, 64, 1), (64, HIRES, 2), (HIRES, 256, 2), (256, LOWRES, 1))  # (in, out, stride) of the block groups
EXTRA_BLOCKS = 5
MIXER_DIM, MIXER_BLOCKS = 512, 12
FEATS = 4 + HIRES + LOWRES  # the mixer's output width: point (2), occlusion, uncertainty, the track features


def head_groups(*, extra: bool) -> int:
    """Backbone groups computed (and stored) in float32 in a float16 run.

    TAPIR's golden is weight-sensitive: rounding the first stage's weights to float16 alone uses 0.9 of the visibility
    limit, and the whole backbone in float32 (float16 convs are no faster on this GPU) leaves 11 % of the tracks
    limit used, against 97 % with the stem and group 0 only. BootsTAPIR passes with group 0, and a float32 backbone
    there costs 20 % time and 2x the peak (the extra convs stay float16).
    """
    return 1 if extra else len(GROUPS)


def fp32(k: str, *, extra: bool) -> bool:
    """Arrays kept float32 whatever the run dtype: the first stage, the heads, the norm and temporal-conv parameters."""
    head = ("stem.", *(f"g{i}." for i in range(head_groups(extra=extra))), "cv.")
    return k.startswith(head) or any(s in k for s in (".bn_", ".ln", ".t1.", ".t2."))


# --------------------------------------------------------------------------- conversion


class _Converter:
    """The checkpoint's tensors in float64 numpy, each read once; `put` stores float32 arrays."""

    def __init__(self, state: Mapping[str, np.ndarray]) -> None:
        self.state = state
        self.used: set[str] = set()
        self.out: dict[str, mx.array] = {}

    def take(self, k: str) -> np.ndarray:
        self.used.add(k)
        return f64(self.state[k])

    def put(self, k: str, a: np.ndarray) -> None:
        self.out[k] = mx.array(np.ascontiguousarray(a, dtype=np.float32))

    def conv(self, name: str, src: str, *, bias: bool = False) -> None:
        """A convolution `[O, I, kh, kw]` as `[O, kh, kw, I]` (+ the bias)."""
        self.put(f"{name}.w", self.take(f"{src}.weight").transpose(0, 2, 3, 1))
        if bias:
            self.put(f"{name}.b", self.take(f"{src}.bias"))

    def linear(self, name: str, src: str) -> None:
        """A Linear `[out, in]` as `[in, out]` (+ the bias)."""
        self.put(f"{name}.w", self.take(f"{src}.weight").T)
        self.put(f"{name}.b", self.take(f"{src}.bias"))

    def backbone(self) -> None:
        r = "resnet_torch"
        self.conv("stem", f"{r}.initial_conv")
        for i in range(len(GROUPS)):
            for j in range(2):
                b, k = f"{r}.block_groups.{i}.blocks.{j}", f"g{i}.{j}"
                if j == 0:
                    self.conv(f"{k}.proj", f"{b}.proj_conv")
                for n in ("bn_0", "bn_1"):
                    self.put(f"{k}.{n}.g", self.take(f"{b}.{n}.weight"))
                    self.put(f"{k}.{n}.b", self.take(f"{b}.{n}.bias"))
                self.conv(f"{k}.c0", f"{b}.conv_0")
                self.conv(f"{k}.c1", f"{b}.conv_1")

    def extra(self) -> None:
        for k in range(EXTRA_BLOCKS):
            b = f"extra_convs.blocks.{k}"
            self.put(f"extra.{k}.ln.w", self.take(f"{b}.layer_norm.weight"))
            self.put(f"extra.{k}.ln.b", self.take(f"{b}.layer_norm.bias"))
            self.conv(f"extra.{k}.c0", f"{b}.conv", bias=True)
            self.conv(f"extra.{k}.c1", f"{b}.conv_1", bias=True)

    def heads(self) -> None:
        m = "torch_cost_volume_track_mods"
        for n in ("hid1", "hid2", "hid3"):
            self.conv(f"cv.{n}", f"{m}.{n}", bias=True)
        self.linear("cv.hid4", f"{m}.hid4")
        self.linear("cv.occ", f"{m}.occ_out")

    def mixer(self) -> None:
        m = "torch_pips_mixer"
        self.linear("mix.in", f"{m}.linear")
        self.put("mix.ln.w", self.take(f"{m}.layer_norm.weight"))
        self.linear("mix.out", f"{m}.linear_1")
        for k in range(MIXER_BLOCKS):
            b = f"{m}.blocks.{k}"
            self.put(f"mix.{k}.ln0", self.take(f"{b}.layer_norm.weight"))
            self.put(f"mix.{k}.ln1", self.take(f"{b}.layer_norm_1.weight"))
            for name, src in (("t1", "mlp1_up"), ("t2", "mlp1_up_1")):
                w = self.take(f"{b}.{src}.weight")  # [4C, 1, 3]: out channel 4c + m reads input channel c (or 4c + m)
                bias = self.take(f"{b}.{src}.bias")
                self.put(f"mix.{k}.{name}.w", w[:, 0].T.reshape(3, -1, 4))  # [3, C, 4]
                if name == "t1":
                    self.put(f"mix.{k}.t1.b", bias.reshape(-1, 4))
                else:  # the groups are summed after this conv: one bias per channel
                    self.put(f"mix.{k}.t2.b", bias.reshape(-1, 4).sum(-1))
            self.linear(f"mix.{k}.up", f"{b}.conv_channels_mixer.mlp2_up")
            self.linear(f"mix.{k}.down", f"{b}.conv_channels_mixer.mlp2_down")


def prepare(state: Mapping[str, np.ndarray]) -> dict[str, mx.array]:
    """The checkpoint (torch tensors) -> float32 arrays: convolutions OHWI, linear weights `[in, out]`, mixer taps."""
    c = _Converter(state)
    c.backbone()
    if any(k.startswith("extra_convs.") for k in state):
        c.extra()
    c.heads()
    c.mixer()
    left = {k for k in state if not k.endswith("num_batches_tracked")} - c.used
    if left:
        msg = f"tapir: checkpoint tensors not converted: {sorted(left)[:5]}"
        raise ValueError(msg)
    return c.out


# --------------------------------------------------------------------------- operations


def _gelu_tanh(x: mx.array) -> mx.array:
    x = x.astype(mx.float32)
    return 0.5 * x * (1 + mx.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


@mx.compile
def _bias_gelu(y: mx.array, b: mx.array) -> mx.array:
    return _gelu_tanh(y + b).astype(y.dtype)


@mx.compile
def _gelu(y: mx.array) -> mx.array:
    return _gelu_tanh(y).astype(y.dtype)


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


def _conv(x: mx.array, w: mx.array, *, stride: int = 1, padding: int = 0) -> mx.array:
    return mx.conv2d(x, w, stride=stride, padding=padding)


@mx.compile
def _unit(x: mx.array) -> mx.array:
    """Features divided by their channel norm (float32)."""
    x = x.astype(mx.float32)
    return x * mx.rsqrt(mx.maximum(mx.sum(x * x, -1, keepdims=True), 1e-12))


@mx.compile
def _tconv(h: mx.array, w1: mx.array, b1: mx.array, w2: mx.array, b2: mx.array) -> mx.array:
    """The mixer block's two depthwise temporal convs (channel multiplier 4, GELU-tanh between, groups summed).

    `h`: `[T, N, C]` float32, time leading. `w1`, `w2`: `[3, C, 4]` taps; `b1`: `[C, 4]`; `b2`: `[C]`.
    """
    t = h.shape[0]
    hp = mx.pad(h, [(1, 1), (0, 0), (0, 0)])
    u = b1 + w1[0] * hp[0:t, ..., None] + w1[1] * hp[1 : t + 1, ..., None] + w1[2] * hp[2 : t + 2, ..., None]
    g = mx.pad(_gelu_tanh(u), [(1, 1), (0, 0), (0, 0), (0, 0)])
    v = w2[0] * g[0:t] + w2[1] * g[1 : t + 1] + w2[2] * g[2 : t + 2]
    return v.sum(-1) + b2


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


def _taps(c: mx.array, size: int) -> tuple[mx.array, mx.array, mx.array]:
    """Border-clamped linear taps of the continuous index `c` into `size` samples: (index 0, index 1, weight 1)."""
    c = mx.clip(c, 0, size - 1)
    i0 = mx.floor(c)
    return i0.astype(mx.int32), mx.minimum(i0 + 1, size - 1).astype(mx.int32), c - i0


def _query_features(grid: mx.array, q: mx.array) -> mx.array:
    """`map_coordinates_3d`: trilinear samples `[Q, C]` of `grid` `[T, H, W, C]` at `q` `(t, y, x)` (256 px)."""
    t, h, w, c = grid.shape
    ct = q[:, 0]
    cy = q[:, 1] * (h / SIZE) - 0.5
    cx = q[:, 2] * (w / SIZE) - 0.5
    flat = grid.reshape(t * h * w, c)
    out = mx.zeros((q.shape[0], c), mx.float32)
    taps = (_taps(ct, t), _taps(cy, h), _taps(cx, w))
    for dt in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                (t0, t1, at), (y0, y1, ay), (x0, x1, ax) = taps
                ti = t1 if dt else t0
                yi = y1 if dy else y0
                xi = x1 if dx else x0
                wgt = (at if dt else 1 - at) * (ay if dy else 1 - ay) * (ax if dx else 1 - ax)
                out = out + mx.take(flat, (ti * h + yi) * w + xi, axis=0).astype(mx.float32) * wgt[:, None]
    return out


# --------------------------------------------------------------------------- the network


class MlxTapir:
    """TAPIR / BootsTAPIR from the converted arrays (`prepare`) in the run dtype `dtype`."""

    def __init__(
        self, arrays: Mapping[str, mx.array], dtype: str, *, frame_chunk: int = 16, query_chunk: int = 64
    ) -> None:
        """Wrap the converted `arrays` (run dtype `dtype`); `frame_chunk` frames and `query_chunk` queries at a time."""
        self.a = dict(arrays)
        self.dt = getattr(mx, dtype)
        self.head = mx.float32 if dtype == "float16" else self.dt  # the first stage's activations
        self.extra = "extra.0.c0.w" in self.a  # BootsTAPIR: extra convs and one more pyramid level
        self.level = 1 if self.extra else 0
        self.head_groups = head_groups(extra=self.extra)
        self.frame_chunk, self.query_chunk = frame_chunk, query_chunk

    # ---- backbone

    def _block(self, x: mx.array, k: str, stride: int, *, proj: bool) -> mx.array:
        a = self.a
        h = _instance_norm(x, a[f"{k}.bn_0.g"], a[f"{k}.bn_0.b"], relu=True)
        shortcut = _conv(h, a[f"{k}.proj.w"], stride=stride) if proj else x
        if stride > 1:
            h = _conv(mx.pad(h, [(0, 0), (0, 2), (0, 2), (0, 0)]), a[f"{k}.c0.w"], stride=stride)
        else:
            h = _conv(h, a[f"{k}.c0.w"], padding=1)
        h = _instance_norm(h, a[f"{k}.bn_1.g"], a[f"{k}.bn_1.b"], relu=True)
        mx.eval(h)
        return _conv(h, a[f"{k}.c1.w"], padding=1) + shortcut

    def frame_features(self, video: mx.array) -> tuple[mx.array, mx.array]:
        """Unit-normalised (hires, lowres) NHWC features of frames `[N, 256, 256, 3]` in `[-1, 1]`."""
        x = video.astype(self.head)
        x = _conv(mx.pad(x, [(0, 0), (2, 4), (2, 4), (0, 0)]), self.a["stem.w"], stride=2)
        outs = []
        for i, (_, _, stride) in enumerate(GROUPS):
            if i == self.head_groups:
                x = x.astype(self.dt)
            for j in range(2):
                x = self._block(x, f"g{i}.{j}", stride if j == 0 else 1, proj=j == 0)
            mx.eval(x)  # the group's activations free before the next one's (a lazy chunk peaks at several GB)
            outs.append(x)
        low = outs[3]
        if self.extra:
            for k in range(EXTRA_BLOCKS):
                low = self._extra_block(low, k)
                mx.eval(low)
        return _unit(outs[1]), _unit(low)

    def _extra_block(self, x: mx.array, k: int) -> mx.array:
        """One `ExtraConvBlock`: the residual adds to the LayerNorm output, not to the block's input."""
        a, p = self.a, f"extra.{k}"
        x = auto_layer_norm(x, a[f"{p}.ln.w"].astype(x.dtype), a[f"{p}.ln.b"].astype(x.dtype), 1e-5)
        h = _bias_gelu(_conv(x, a[f"{p}.c0.w"], padding=1), a[f"{p}.c0.b"])
        return x + _conv(h, a[f"{p}.c1.w"], padding=1) + a[f"{p}.c1.b"]

    # ---- the cost volume

    def _initial(self, q_low: mx.array, low: mx.array, q: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Points `[T, Q, 2]` `(x, y)` (256 raster), occlusion and uncertainty logits `[T, Q]` of the queries."""
        a = self.a
        t, h, w, c = low.shape
        n = q_low.shape[0]
        cost = mx.matmul(q_low[None], low.reshape(t, h * w, c).swapaxes(1, 2))  # [T, Q, HW]
        hid = mx.maximum(_conv(cost.reshape(t * n, h, w, 1), a["cv.hid1.w"], padding=1) + a["cv.hid1.b"], 0)
        pos = _conv(hid, a["cv.hid2.w"], padding=1) + a["cv.hid2.b"]
        points = _soft_argmax(pos.reshape(t, n, h, w)) * mx.array([SIZE / w, SIZE / h], mx.float32)
        is_query = mx.round(q[:, 0])[None, :] == mx.arange(t, dtype=mx.float32)[:, None]  # [T, Q]
        points = mx.where(is_query[..., None], q[None, :, 1:][..., ::-1], points)
        occ = mx.maximum(
            _conv(mx.pad(hid, [(0, 0), (0, 2), (0, 2), (0, 0)]), a["cv.hid3.w"], stride=2) + a["cv.hid3.b"], 0
        )
        occ = occ.mean((1, 2))  # [T * Q, 32]
        occ = mx.maximum(occ @ a["cv.hid4.w"] + a["cv.hid4.b"], 0) @ a["cv.occ.w"] + a["cv.occ.b"]
        occ = occ.reshape(t, n, 2)
        return points, occ[..., 0], occ[..., 1]

    # ---- the refinement

    def _mixer_block(self, x: mx.array, k: int) -> mx.array:
        a, p = self.a, f"mix.{k}"
        t, n, c = x.shape
        h = auto_layer_norm(x, a[f"{p}.ln0"].astype(x.dtype), None, 1e-5)
        x = x + _tconv(h, a[f"{p}.t1.w"], a[f"{p}.t1.b"], a[f"{p}.t2.w"], a[f"{p}.t2.b"])
        h = auto_layer_norm(x, a[f"{p}.ln1"].astype(x.dtype), None, 1e-5).astype(self.dt).reshape(t * n, c)
        h = _gelu(mx.addmm(a[f"{p}.up.b"], h, a[f"{p}.up.w"]))
        return x + mx.addmm(a[f"{p}.down.b"], h, a[f"{p}.down.w"]).astype(mx.float32).reshape(t, n, c)

    def _mixer(self, x: mx.array) -> mx.array:
        a = self.a
        t, n, c = x.shape
        x = (
            mx.addmm(a["mix.in.b"], x.astype(self.dt).reshape(t * n, c), a["mix.in.w"])
            .astype(mx.float32)
            .reshape(t, n, -1)
        )
        for k in range(MIXER_BLOCKS):
            x = self._mixer_block(x, k)
            mx.eval(x)  # the block's temporal-conv temporaries free before the next (lazy: 8x the peak, same time)
        x = auto_layer_norm(x, a["mix.ln.w"].astype(x.dtype), None, 1e-5).astype(self.dt)
        return mx.addmm(a["mix.out.b"], x.reshape(t * n, -1), a["mix.out.w"]).astype(mx.float32).reshape(t, n, -1)

    def _refine(
        self,
        queries: list[mx.array],
        pyramid: list[mx.array],
        state: tuple[mx.array, mx.array, mx.array],
        last: mx.array | None,
    ) -> tuple[tuple[mx.array, mx.array, mx.array], mx.array]:
        """One PIPs step: local correlations around the points, the mixer's update of points, logits and features."""
        points, occ, expd = state
        t, n = occ.shape
        offsets = mx.array([(i, j) for i in range(-3, 4) for j in range(-3, 4)], mx.float32)  # (dy, dx)
        corrs = []
        for i, (query, grid) in enumerate(zip(queries, pyramid, strict=True)):
            _, h, w, _ = grid.shape
            y = points[..., 1:] * (h / SIZE) + offsets[:, 0]  # [T, Q, 49]
            x = points[..., :1] * (w / SIZE) + offsets[:, 1]
            norm = mx.stack([2 * (x / h) - 1, 2 * (y / h) - 1], -1)  # as upstream: both normalised by the height
            nb = grid_sample(grid, norm, align_corners=False, border=False)  # [T, Q, 49, C]
            if last is None:
                q = query[None, :, :, None]
            else:
                q = (last[..., :HIRES] if i == 0 else last[..., HIRES:])[..., None]
            corrs.append((nb @ q.astype(nb.dtype))[..., 0].astype(mx.float32))
        if last is None:
            feats = mx.broadcast_to(mx.concatenate([queries[0], queries[1]], -1)[None], (t, n, FEATS - 4))
        else:
            feats = last
        x = mx.concatenate([mx.zeros_like(points), occ[..., None], expd[..., None], feats, *corrs], -1)
        res = self._mixer(x)
        state = (points + res[..., :2], occ + res[..., 2], expd + res[..., 3])
        return state, feats + res[..., 4:]

    # ---- the offline pass

    def encode(self, frame: Callable[[int], mx.array], n: int) -> tuple[mx.array, mx.array]:
        """Features `[T, 64, 64, 128]`, `[T, 32, 32, 256]` of the `n` frames `frame(t)` (`[1, 3, H, W]` in `[0, 1]`)."""
        hires, lowres = [], []
        for s in range(0, n, self.frame_chunk):
            clip = []
            for t in range(s, min(n, s + self.frame_chunk)):
                x = frame(t)
                if x.shape[-2:] != (SIZE, SIZE):
                    x = mlx_resize.antialias(x, (SIZE, SIZE), "bilinear")
                clip.append(x.transpose(0, 2, 3, 1) * 2 - 1)
            a, b = self.frame_features(mx.concatenate(clip))
            mx.eval(a, b)
            hires.append(a)
            lowres.append(b)
        return mx.concatenate(hires), mx.concatenate(lowres)

    def track(self, hires: mx.array, lowres: mx.array, q: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Points `[T, Q, 2]` `(x, y)` (256 px), occlusion and uncertainty logits `[T, Q]` of queries `(t, y, x)`."""
        pyramid = [hires, lowres]
        for _ in range(self.level):
            _, h, w, c = pyramid[-1].shape
            pyramid.append(pyramid[-1].reshape(-1, h // 2, 2, w // 2, 2, c).mean((2, 4)))
        qh, ql = _query_features(hires, q), _query_features(lowres, q)
        out = []
        for s in range(0, q.shape[0], self.query_chunk):
            c = slice(s, s + self.query_chunk)
            queries = [qh[c], ql[c]] + [ql[c]] * self.level
            state, last = self._initial(ql[c], lowres, q[c]), None
            for _ in range(PIPS_ITERS):
                state, last = self._refine(queries, pyramid, state, last)
                mx.eval(*state, last)
            out.append(state)
        return tuple(mx.concatenate([o[i] for o in out], 1) for i in range(3))

    def __call__(
        self, frame: Callable[[int], mx.array], n: int, size: tuple[int, int], queries: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Tracks `[T, Q, 2]` `(x, y)` in input pixels and visibility `[T, Q]` of `queries` `[Q, 3]` `(t, x, y)`."""
        h, w = size
        scale = mx.array([SIZE / w, SIZE / h], mx.float32)
        hires, lowres = self.encode(frame, n)
        q = mx.concatenate([queries[:, :1], ((queries[:, 1:] + 0.5) * scale)[:, ::-1]], 1)
        points, occ, expd = self.track(hires, lowres, q)
        visibility = (1 - mx.sigmoid(occ)) * (1 - mx.sigmoid(expd))
        return points / scale - 0.5, visibility
