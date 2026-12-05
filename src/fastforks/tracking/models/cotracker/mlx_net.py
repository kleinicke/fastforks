"""CoTracker3 in MLX operations, no exported graph.

Iterative point tracking over a window (`net/cotracker3_online.py`): a CNN (`fnet`, instance norms) encodes every frame
at 384 x 512 into 128-d features at 1/4 resolution, a 4-level pyramid (2 x 2 average pooling) of L2-normalised
features is correlated with the query's 7 x 7 support features around each track point, and six iterations of a
transformer (time attention over the window's frames, space attention through 64 virtual tracks) refine the points,
visibility and confidence logits. Offline the window is the whole video; online it is 16 frames, advanced by 8.

Beside the layers, the port differs from the exported graph in these places:

- The correlation of a track point is a gather of the 8 x 8 integer window of each level (border: index clamp, as
  `grid_sample`'s border padding) and one batched GEMM with the query's 49 support features, then the bilinear blend of
  the correlations by the point's fractional offset (bilinear interpolation is linear in the features) in float32,
  written as the MLP's 2401 inputs padded to 2408. Track points are processed in chunks, each evaluated before the
  next, so that the gathered windows of one chunk bound the transient peak.
- The correlation MLP's second layer (384 -> 256 per level) and the transformer's input projection are one matrix: the
  two are linear with nothing between them, so the four levels' hidden activations go through one `[1536, 384]` GEMM
  (`cm.2`, composed in float64 at conversion), beside the small `[vis, conf, positional encoding]` GEMM (`in`). The
  time embedding is added after the projection: `tproj` is its projection (float32, linear interpolation to the video's
  length commutes with it).
- Frames are resized (bilinear, align_corners) and the CNN's four feature maps are resampled to 1/4 resolution by host
  matrices (two batched matmuls in float32); the CNN runs one frame at a time, the instance norm is a layer norm over
each channel's pixels, and a pipeline of two stages in flight (`_Pipe`) bounds the lazy graph's transient memory.

Track points, visibility and confidence logits stay float32 whatever the run dtype, as do the instance-norm and
layer-norm statistics, the feature normalisation and pooling, the positional encoding and the correlation blend.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import attention, mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


LAYOUT = "cotracker-v1"
SOURCES = (Path(__file__),)

SIZE = (384, 512)  # the network's input (H, W): upstream's model_resolution
STRIDE = 4  # feature map resolution: 1 / STRIDE
LEVELS, RADIUS = 4, 3  # correlation pyramid levels, window radius (7 x 7)
TAPS = (2 * RADIUS + 1) ** 2  # 49 support features / correlations per tap
CORR = TAPS * TAPS  # 2401 correlations per level
CORR_PAD = 2408  # CORR rounded up to a multiple of 8
ITERS = 6  # upstream predictors' iterations
SUPPORT_GRID = 6  # the offline predictor's support grid (6 x 6 frame-0 queries)
THRESHOLD = {False: 0.9, True: 0.6}  # upstream predictors' visibility thresholds (offline, online)
HIDDEN = 384  # the transformer's width
HEADS = 8
HEAD_DIM = 48
VIRTUAL = 64  # virtual tracks
DEPTH = 3  # (time block, space block) pairs
SMALL = 88  # [vis, conf, 84 positional encoding] padded to a multiple of 8
CHUNK = 1  # frames per CNN call
CORR_ROWS = 8192  # (track, frame) pairs per correlation chunk

_FP32_PREFIXES = ("tproj",)


def fp32(k: str) -> bool:
    """Arrays kept float32 whatever the run dtype: the time embedding's projection (see the module docstring)."""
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

    def linear(self, name: str, src: str) -> None:
        """A Linear `[out, in]` as `[in, out]` (+ the bias)."""
        self.put(f"{name}.w", self.take(f"{src}.weight").T)
        self.put(f"{name}.b", self.take(f"{src}.bias"))

    def conv(self, name: str, src: str) -> None:
        """A conv `[out, in, kh, kw]` as OHWI, its bias dropped (an instance norm follows)."""
        self.put(f"{name}.w", self.take(f"{src}.weight").transpose(0, 2, 3, 1))
        self.drop(f"{src}.bias")

    def encoder(self) -> None:
        self.conv("enc.conv1", "fnet.conv1")
        for i in range(1, 5):
            for j in range(2):
                src, name = f"fnet.layer{i}.{j}", f"enc.l{i}.{j}"
                self.conv(f"{name}.c1", f"{src}.conv1")
                self.conv(f"{name}.c2", f"{src}.conv2")
                if f"{src}.downsample.0.weight" in self.state:
                    self.put(f"{name}.ds.w", self.take(f"{src}.downsample.0.weight")[:, :, 0, 0].T)
                    self.drop(f"{src}.downsample.0.bias")
        self.conv("enc.conv2", "fnet.conv2")
        self.put("enc.conv3.w", self.take("fnet.conv3.weight")[:, :, 0, 0].T)
        self.put("enc.conv3.b", self.take("fnet.conv3.bias"))

    def correlation(self) -> None:
        """The correlation MLP's first layer (K padded) and its second composed with the input projection."""
        w1 = self.take("corr_mlp.fc1.weight").T  # [2401, 384]
        self.put("cm.1.w", np.concatenate([w1, np.zeros((CORR_PAD - CORR, HIDDEN), np.float32)]))
        self.put("cm.1.b", self.take("corr_mlp.fc1.bias"))
        w2 = self.take("corr_mlp.fc2.weight").astype(np.float64).T  # [384, 256]
        b2 = self.take("corr_mlp.fc2.bias").astype(np.float64)
        win = self.take("updateformer.input_transform.weight").astype(np.float64)  # [384, 1110]
        bin_ = self.take("updateformer.input_transform.bias").astype(np.float64)
        cols = [win[:, 2 + 256 * i : 2 + 256 * (i + 1)].T for i in range(LEVELS)]  # [256, 384] each
        self.put("cm.2.w", np.concatenate([w2 @ c for c in cols]))  # [1536, 384]
        self.put("cm.2.b", bin_ + sum(b2 @ c for c in cols))
        small = np.zeros((SMALL, HIDDEN), np.float64)
        small[:2] = win[:, :2].T  # vis, conf
        small[2:86] = win[:, 2 + 256 * LEVELS :].T  # the positional encoding
        self.put("in.small.w", small)
        # the time embedding added to the input is projected here (the projection is linear)
        self.put("tproj", self.take("time_emb")[0].astype(np.float64) @ win.T)

    def block(self, name: str, src: str, *, cross: bool) -> None:
        """An `AttnBlock` (q / k / v in one GEMM) or a `CrossAttnBlock` (q, kv; the context's LayerNorm)."""
        if cross:
            a = f"{src}.cross_attn"
            self.linear(f"{name}.q", f"{a}.to_q")
            self.linear(f"{name}.kv", f"{a}.to_kv")
            self.put(f"{name}.nc.g", self.take(f"{src}.norm_context.weight"))
            self.put(f"{name}.nc.b", self.take(f"{src}.norm_context.bias"))
        else:
            a = f"{src}.attn"
            self.put(f"{name}.qkv.w", np.concatenate([self.take(f"{a}.to_q.weight"), self.take(f"{a}.to_kv.weight")]).T)
            self.put(f"{name}.qkv.b", np.concatenate([self.take(f"{a}.to_q.bias"), self.take(f"{a}.to_kv.bias")]))
        self.linear(f"{name}.o", f"{a}.to_out")
        self.linear(f"{name}.fc1", f"{src}.mlp.fc1")
        self.linear(f"{name}.fc2", f"{src}.mlp.fc2")

    def updateformer(self) -> None:
        uf = "updateformer"
        self.put("uf.virt", self.take(f"{uf}.virual_tracks")[0, :, 0])
        for k in range(DEPTH):
            self.block(f"uf.t{k}", f"{uf}.time_blocks.{k}", cross=False)
            self.block(f"uf.sv{k}", f"{uf}.space_virtual_blocks.{k}", cross=False)
            self.block(f"uf.p2v{k}", f"{uf}.space_point2virtual_blocks.{k}", cross=True)
            self.block(f"uf.v2p{k}", f"{uf}.space_virtual2point_blocks.{k}", cross=True)
        self.put(
            "uf.head.w",
            np.concatenate([self.take(f"{uf}.flow_head.weight"), self.take(f"{uf}.vis_conf_head.weight")]).T,
        )
        self.put(
            "uf.head.b", np.concatenate([self.take(f"{uf}.flow_head.bias"), self.take(f"{uf}.vis_conf_head.bias")])
        )


def prepare(state: Mapping[str, Any]) -> dict[str, mx.array]:
    """The checkpoint (torch tensors, upstream's names) -> float32 arrays: OHWI convs, `[in, out]` linear weights."""
    c = _Converter(state)
    c.encoder()
    c.correlation()
    c.updateformer()
    left = {k for k in state if not k.endswith("num_batches_tracked")} - c.used
    if left:
        msg = f"cotracker: checkpoint tensors not converted: {sorted(left)[:5]}"
        raise ValueError(msg)
    return c.out


# --------------------------------------------------------------------------- host tables


def _bilinear(out: int, n: int, *, align: bool) -> np.ndarray:
    """`[out, n]` weights of `F.interpolate(mode="bilinear" / "linear")` along one axis (no antialias)."""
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


def support_grid() -> np.ndarray:
    """Upstream's `get_points_on_a_grid(6, SIZE)`: `[36, 2]` (x, y) in row-major order."""
    h, w = SIZE
    margin = w / 64
    ys = np.linspace(margin, h - margin, SUPPORT_GRID, dtype=np.float32)
    xs = np.linspace(margin, w - margin, SUPPORT_GRID, dtype=np.float32)
    return np.stack(np.meshgrid(xs, ys, indexing="xy"), -1).reshape(-1, 2).astype(np.float32)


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


def _inorm(x: mx.array) -> mx.array:
    """Instance norm (no affine, eps 1e-5) of `[N, H, W, C]`: a LayerNorm over each channel's pixels."""
    n, h, w, c = x.shape
    y = auto_layer_norm(x.transpose(0, 3, 1, 2).reshape(n, c, h * w), None, None, 1e-5)
    return y.reshape(n, c, h, w).transpose(0, 2, 3, 1)


@mx.compile
def _inorm_relu(x: mx.array) -> mx.array:
    return mx.maximum(_inorm(x), 0)


@mx.compile
def _res_relu(skip: mx.array, x: mx.array) -> mx.array:
    return mx.maximum(skip + x, 0)


@mx.compile
def _norm_pool(y: mx.array) -> list[mx.array]:
    """The features `[N, h, w, C]` L2-normalised over the channels and the pyramid of 2 x 2 average pools (float32)."""
    f = y.astype(mx.float32)
    f = f * mx.rsqrt(mx.maximum(mx.sum(mx.square(f), -1, keepdims=True), 1e-12))
    out = [f]
    for _ in range(LEVELS - 1):
        n, h, w, c = f.shape
        f = mx.mean(f.reshape(n, h // 2, 2, w // 2, 2, c), (2, 4))
        out.append(f)
    return out


@mx.compile
def _calibrate(p: mx.array, thr: float) -> mx.array:
    """Upstream's score rescaled so that `thr` -> 0.5 (piecewise linear, monotone, [0, 1] -> [0, 1])."""
    return mx.where(p < thr, p * (0.5 / thr), 0.5 + (p - thr) * (0.5 / (1 - thr)))


@mx.compile
def _index(frame: mx.array, c: mx.array, size: mx.array) -> tuple[mx.array, mx.array]:
    """Flat row indices `[..., 8 (x), 8 (y)]` of the 8 x 8 windows around `c` `[..., 2]` and the fractional offsets.

    `size` `[4, 8]` int32: the level's w - 1, h - 1, w and h * w, each repeated. Arrays, because a Python int is
    written into the fused kernel's source (one Metal library per level, each about 0.25 s of a first-ever call).
    """
    c0 = mx.floor(c)
    k = mx.arange(-RADIUS, RADIUS + 2, dtype=mx.int32)
    xs = mx.clip(c0[..., 0:1].astype(mx.int32) + k, 0, size[0])
    ys = mx.clip(c0[..., 1:2].astype(mx.int32) + k, 0, size[1])
    idx = frame[..., None, None] * size[3] + ys[..., None, :] * size[2] + xs[..., :, None]
    return idx, c - c0


@mx.compile
def _lerp(g: mx.array, fr: mx.array) -> mx.array:
    """Bilinear blend of `g` `[..., 8 (x), 8 (y), C]` by the offsets `fr` `[..., 2]` -> `[..., 7, 7, C]` (g's dtype)."""
    fx = fr[..., 0][..., None, None, None].astype(g.dtype)
    fy = fr[..., 1][..., None, None, None].astype(g.dtype)
    a, b = g[..., :, : 2 * RADIUS + 1, :], g[..., :, 1:, :]
    gy = a + fy * (b - a)
    a, b = gy[..., : 2 * RADIUS + 1, :, :], gy[..., 1:, :, :]
    return a + fx * (b - a)


@mx.compile
def _corr_input(g: mx.array, fr: mx.array) -> mx.array:
    """The correlations `g` `[n, S, 8, 8, 49]` blended -> the MLP's `[n * S, 2408]` rows (zero padded)."""
    y = _lerp(g, fr)
    n, s = y.shape[:2]
    y = y.reshape(n * s, CORR)
    return mx.concatenate([y, mx.zeros((n * s, CORR_PAD - CORR), y.dtype)], -1)


@mx.compile
def _small(c: mx.array, vis: mx.array, conf: mx.array, scale: mx.array, scales: mx.array) -> mx.array:
    """`[vis, conf, positional encoding of the neighbours' offsets]` `[N, S, 88]` float32 (`posenc(rel / scale)`).

    `c` `[N, S, 2]` track points (level 0), `scale` `[4]`, `scales` `[10, 1]` the encoding's frequencies.
    """
    n, s, _ = c.shape
    fwd = mx.concatenate([c[:, :-1] - c[:, 1:], mx.zeros((n, 1, 2), c.dtype)], 1)
    bwd = mx.concatenate([mx.zeros((n, 1, 2), c.dtype), c[:, 1:] - c[:, :-1]], 1)
    x = mx.concatenate([fwd, bwd], -1) / scale
    xb = (x[..., None, :] * scales).reshape(n, s, -1)
    four = mx.sin(mx.concatenate([xb, xb + 0.5 * math.pi], -1))
    return mx.concatenate([vis[..., None], conf[..., None], x, four, mx.zeros((n, s, 2), c.dtype)], -1)


@mx.compile
def _add_time(y: mx.array, t: mx.array) -> mx.array:
    """`y` `[N * S, 384]` plus the projected time embedding `t` `[S, 384]` (rows are track-major)."""
    s = t.shape[0]
    return (y.astype(mx.float32).reshape(-1, s, HIDDEN) + t).astype(y.dtype)


@mx.compile
def _step(c: mx.array, vis: mx.array, conf: mx.array, d: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """The float32 state plus the update's output `d` `[N, S, 4]` (flow, visibility, confidence)."""
    d = d.astype(mx.float32)
    return c + d[..., :2], vis + d[..., 2], conf + d[..., 3]


class _Pipe:
    """Bounds the work in flight to two stages: a stage's transients are freed only when its command buffer completes.

    `pipe(x)` queues `x` and waits for the stage queued before it, so the GPU runs this stage while the host builds the
    next one (an `mx.eval` after each stage would idle the GPU meanwhile); returns `x`.
    """

    def __init__(self) -> None:
        self.prev: mx.array | None = None

    def __call__(self, x: mx.array) -> mx.array:
        mx.async_eval(x)
        if self.prev is not None:
            mx.eval(self.prev)
        self.prev = x
        return x


# --------------------------------------------------------------------------- the network


class MlxCotracker:
    """CoTracker3 (offline or online) from the converted arrays (`prepare`) in the run dtype `dtype`."""

    def __init__(self, arrays: Mapping[str, mx.array], dtype: str, *, online: bool, window_len: int) -> None:
        """Wrap the converted `arrays` (run dtype `dtype`)."""
        self.a = dict(arrays)
        self.dt = getattr(mx, dtype)
        self.online, self.win = online, window_len
        self._mats: dict[tuple, mx.array] = {}
        self._time: dict[int, mx.array] = {}
        self.scale4 = mx.array([SIZE[1] / STRIDE, SIZE[0] / STRIDE] * 2, mx.float32)
        self.freqs = mx.array(2.0 ** np.arange(10, dtype=np.float32))[:, None]
        h, w = SIZE[0] // STRIDE, SIZE[1] // STRIDE
        self.shapes = [(h >> i, w >> i) for i in range(LEVELS)]

    # ---- host tables as arrays

    def _mat(self, out: int, n: int, *, align: bool) -> mx.array:
        key = (out, n, align)
        if key not in self._mats:
            self._mats[key] = mx.array(_bilinear(out, n, align=align))
        return self._mats[key]

    def _resample(self, x: mx.array, out_h: int, out_w: int) -> mx.array:
        """`x` `[N, h, w, C]` bilinearly (align_corners) resampled to `out_h x out_w` (two batched matmuls, float32)."""
        n, h, w, c = x.shape
        y = self._mat(out_h, h, align=True) @ x.astype(mx.float32).reshape(n, h, w * c)  # [N, oh, w * c]
        return (self._mat(out_w, w, align=True) @ y.reshape(n * out_h, w, c)).reshape(n, out_h, out_w, c)

    # ---- the feature CNN

    def _conv(self, x: mx.array, name: str, **kw: tuple[int, int] | int) -> mx.array:
        """Convolution `name` in the dtype of its weights: a float32 island takes float32 activations (see `fp32`)."""
        w = self.a[f"{name}.w"]
        return mx.conv2d(x.astype(w.dtype), w, **kw)

    def _resblock(self, x: mx.array, name: str, stride: int) -> mx.array:
        a = self.a
        y = _inorm_relu(self._conv(x, f"{name}.c1", stride=stride, padding=1))
        y = _inorm_relu(self._conv(y, f"{name}.c2", padding=1))
        if stride == 1:
            return _res_relu(x, y)
        n, h, w, c = x.shape
        s = x[:, ::stride, ::stride].reshape(-1, c) @ a[f"{name}.ds.w"]
        return _res_relu(_inorm(s.reshape(n, (h + 1) // 2, (w + 1) // 2, -1)), y)

    def _fnet(self, x: mx.array) -> list[mx.array]:
        """`[N, 384, 512, 3]` frames in `[-1, 1]` -> the flat feature pyramid, `[N * h_l * w_l, 128]` per level."""
        a = self.a
        n = x.shape[0]
        h, w = self.shapes[0]
        pipe = _Pipe()
        x = pipe(_inorm_relu(self._conv(x.astype(self.dt), "enc.conv1", stride=2, padding=3)))
        feats = []
        for i in range(1, 5):
            for j in range(2):
                x = self._resblock(x, f"enc.l{i}.{j}", 2 if (i > 1 and j == 0) else 1)
                x = pipe(x)
            feats.append(self._resample(x, h, w) if x.shape[1:3] != (h, w) else x.astype(mx.float32))
            feats[-1] = pipe(feats[-1])
        y = mx.concatenate(feats, -1)  # float32 `[N, h, w, 416]`
        y = _inorm_relu(self._conv(y, "enc.conv2", padding=1))
        y = mx.addmm(a["enc.conv3.b"], y.astype(self.dt).reshape(n * h * w, 256), a["enc.conv3.w"])
        return [f.astype(self.dt).reshape(-1, f.shape[-1]) for f in _norm_pool(y.reshape(n, h, w, -1))]

    def _prep(self, frame: mx.array, size: tuple[int, int]) -> mx.array:
        """A frame `[1, 3, H, W]` in `[0, 1]` -> `[1, 384, 512, 3]` resized (align_corners) and scaled to `[-1, 1]`."""
        h, w = size
        if (h, w) != SIZE:
            frame = self._mat(SIZE[0], h, align=True) @ (frame @ self._mat(SIZE[1], w, align=True).T)
        return frame.transpose(0, 2, 3, 1) * 2 - 1

    def encode(self, frames: Callable[[int], mx.array], a: int, b: int, size: tuple[int, int]) -> list[mx.array]:
        """The flat feature pyramid of frames `a..b-1`, `[(b - a) * h_l * w_l, 128]` per level."""
        parts = []
        for s in range(a, b, CHUNK):
            x = mx.concatenate([self._prep(frames(t), size) for t in range(s, min(b, s + CHUNK))])
            f = self._fnet(x)
            mx.eval(f)
            parts.append(f)
        if len(parts) == 1:
            return parts[0]
        out = []
        for i in range(LEVELS):  # one level at a time: the parts of a level are freed once joined
            out.append(mx.concatenate([p[i] for p in parts]))
            mx.eval(out[-1])
            for p in parts:
                p[i] = None
        return out

    # ---- the correlation

    def _window(self, lvl: mx.array, i: int, frame: mx.array, c: mx.array) -> tuple[mx.array, mx.array]:
        """The 8 x 8 windows of level `i` `lvl` (flat) at `frame` around `c` (level 0): `[..., 8, 8, 128]`, offsets."""
        h, w = self.shapes[i]
        size = mx.broadcast_to(mx.array([w - 1, h - 1, w, h * w], mx.int32)[:, None], (4, 2 * RADIUS + 2))
        idx, fr = _index(frame, c / 2**i, size)
        return lvl[idx], fr

    def support(self, levels: list[mx.array], qf: mx.array, qxy: mx.array) -> list[mx.array]:
        """Per level the queries' support features `[N, 128, 49]` at frames `qf` `[N]`, level-0 points `qxy`."""
        out = []
        for i, lvl in enumerate(levels):
            g, fr = self._window(lvl, i, qf, qxy)  # [N, 8, 8, 128]
            s = _lerp(g.astype(mx.float32), fr)  # [N, 7, 7, 128]
            out.append(s.reshape(s.shape[0], TAPS, -1).transpose(0, 2, 1).astype(self.dt))
        return out

    def _correlate(self, levels: list[mx.array], sup: list[mx.array], c: mx.array, a: int, b: int) -> mx.array:
        """The correlation MLP's hidden state, all levels, composed with the input projection: `[(b - a) * S, 384]`."""
        w = self.a
        n, s = b - a, c.shape[1]
        frame = mx.broadcast_to(mx.arange(s, dtype=mx.int32), (n, s))
        hidden = []
        for i, lvl in enumerate(levels):
            g, fr = self._window(lvl, i, frame, c[a:b])  # [n, S, 8, 8, 128]
            cw = g.reshape(n, s * 64, -1) @ sup[i][a:b]  # [n, S * 64, 49]
            buf = _corr_input(cw.reshape(n, s, 8, 8, TAPS), fr)
            hidden.append(_gelu(mx.addmm(w["cm.1.b"], buf, w["cm.1.w"])))
            mx.eval(hidden[-1])
        return mx.addmm(w["cm.2.b"], mx.concatenate(hidden, -1), w["cm.2.w"])

    # ---- the transformer

    @staticmethod
    def _ln(x: mx.array, g: mx.array | None = None, b: mx.array | None = None, eps: float = 1e-6) -> mx.array:
        return auto_layer_norm(x, g, b, eps)

    def _mha(self, q: mx.array, k: mx.array, v: mx.array, name: str, x: mx.array) -> mx.array:
        """Attention of `q` `[B, Lq, C]` over `k`, `v` `[B, Lk, C]` (8 heads), its output layer, the residual on `x`."""
        bs, lq, c = q.shape
        lk = k.shape[1]

        def heads(t: mx.array, ln: int) -> mx.array:
            return t.reshape(bs, ln, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)

        o = attention(heads(q, lq), heads(k, lk), heads(v, lk), scale=HEAD_DIM**-0.5)
        o = mx.addmm(self.a[f"{name}.o.b"], o.transpose(0, 2, 1, 3).reshape(bs * lq, c), self.a[f"{name}.o.w"])
        return x + o.reshape(bs, lq, c)

    def _mlp(self, x: mx.array, name: str) -> mx.array:
        a = self.a
        bs, ln, c = x.shape
        h = _gelu_tanh(mx.addmm(a[f"{name}.fc1.b"], self._ln(x).reshape(-1, c), a[f"{name}.fc1.w"]))
        return x + mx.addmm(a[f"{name}.fc2.b"], h, a[f"{name}.fc2.w"]).reshape(bs, ln, c)

    def _self_block(self, x: mx.array, name: str) -> mx.array:
        """`AttnBlock` on `[B, L, 384]`."""
        a = self.a
        bs, ln, c = x.shape
        qkv = mx.addmm(a[f"{name}.qkv.b"], self._ln(x).reshape(-1, c), a[f"{name}.qkv.w"]).reshape(bs, ln, 3, c)
        return self._mlp(self._mha(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], name, x), name)

    def _cross_block(self, x: mx.array, ctx: mx.array, name: str) -> mx.array:
        """`CrossAttnBlock`: `x` `[B, Lq, 384]` attends to `ctx` `[B, Lk, 384]`."""
        a = self.a
        bs, lq, c = x.shape
        lk = ctx.shape[1]
        q = mx.addmm(a[f"{name}.q.b"], self._ln(x).reshape(-1, c), a[f"{name}.q.w"]).reshape(bs, lq, c)
        cn = self._ln(ctx, a[f"{name}.nc.g"], a[f"{name}.nc.b"], 1e-5).reshape(-1, c)
        kv = mx.addmm(a[f"{name}.kv.b"], cn, a[f"{name}.kv.w"]).reshape(bs, lk, 2, c)
        return self._mlp(self._mha(q, kv[:, :, 0], kv[:, :, 1], name, x), name)

    def _updateformer(self, tok: mx.array) -> mx.array:
        """`EfficientUpdateFormer` on the input tokens `[N, S, 384]` -> `[N, S, 4]` (flow, visibility, confidence)."""
        a = self.a
        n, s, c = tok.shape
        x = mx.concatenate([tok, mx.broadcast_to(a["uf.virt"][:, None, :], (VIRTUAL, s, c))], 0)  # [N + 64, S, C]
        for k in range(DEPTH):
            x = self._self_block(x, f"uf.t{k}")
            st = x.transpose(1, 0, 2)  # [S, N + 64, C]
            pt, vt = st[:, :n], st[:, n:]
            vt = self._self_block(self._cross_block(vt, pt, f"uf.v2p{k}"), f"uf.sv{k}")
            mx.eval(vt)
            pt = self._cross_block(pt, vt, f"uf.p2v{k}")
            x = mx.concatenate([pt, vt], 1).transpose(1, 0, 2)
            mx.eval(x)  # bounds the transient peak (see `_Pipe`)
        d = mx.addmm(a["uf.head.b"], x[:n].reshape(-1, c), a["uf.head.w"])
        return d.reshape(n, s, 4)

    # ---- the iterations

    def _time_proj(self, s: int) -> mx.array:
        """The projected time embedding for `s` frames `[s, 384]` (float32): linear interpolation of the table."""
        if s not in self._time:
            table = self.a["tproj"]
            self._time[s] = self._mat(s, table.shape[0], align=False) @ table if s != table.shape[0] else table
        return self._time[s]

    def refine(  # noqa: PLR0913 - the window state (levels, support, coords, vis, conf)
        self,
        levels: list[mx.array],
        sup: list[mx.array],
        coords: mx.array,
        vis: mx.array,
        conf: mx.array,
        *,
        iters: int = ITERS,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Upstream's iterations on one window: level-0 `coords` `[S, N, 2]`, logits `vis`, `conf` `[S, N]`."""
        a = self.a
        s, n = coords.shape[:2]
        t = self._time_proj(s)
        c, v, f = mx.contiguous(coords.transpose(1, 0, 2)), mx.contiguous(vis.T), mx.contiguous(conf.T)
        step = max(1, CORR_ROWS * 3 // 2 // self.dt.size // s)  # rows per chunk: bounds the gathered windows' bytes
        for _ in range(iters):
            parts = []
            for lo in range(0, n, step):
                p = self._correlate(levels, sup, c, lo, min(n, lo + step))
                mx.eval(p)
                parts.append(p)
            part = mx.concatenate(parts) if len(parts) > 1 else parts[0]
            small = _small(c, v, f, self.scale4, self.freqs).astype(self.dt).reshape(n * s, SMALL)
            tok = _add_time(mx.addmm(part, small, a["in.small.w"]), t)
            c, v, f = _step(c, v, f, self._updateformer(tok))
            mx.eval(c, v, f)
        return c.transpose(1, 0, 2), v.T, f.T

    # ---- the tracking loops

    def __call__(
        self, frames: Callable[[int], mx.array], n: int, size: tuple[int, int], queries: np.ndarray
    ) -> tuple[mx.array, mx.array]:
        """Tracks `[n, Q, 2]` (input pixels) and visibility `[n, Q]` of `queries` `[Q, 3]` (frame, x, y)."""
        h, w = size
        sc = np.array([(SIZE[1] - 1) / (w - 1), (SIZE[0] - 1) / (h - 1)], np.float32)
        q = np.asarray(queries, np.float32)
        return (self._online if self.online else self._offline)(frames, n, size, q, sc)

    def _offline(
        self, frames: Callable[[int], mx.array], n: int, size: tuple[int, int], q: np.ndarray, sc: np.ndarray
    ) -> tuple[mx.array, mx.array]:
        """`CoTrackerPredictor._compute_sparse_tracks` with the support grid: the whole video is one window."""
        nq = len(q)
        grid = support_grid()
        qs = np.concatenate(
            [
                np.concatenate([q[:, :1], q[:, 1:] * sc], 1),
                np.concatenate([np.zeros((len(grid), 1), np.float32), grid], 1),
            ]
        )
        qf = qs[:, 0].astype(np.int64)
        qxy = (qs[:, 1:] / STRIDE).astype(np.float32)
        levels = self.encode(frames, 0, n, size)
        sup = self.support(levels, mx.array(qf.astype(np.int32)), mx.array(qxy))
        mx.eval(sup)
        coords = mx.broadcast_to(mx.array(qxy)[None], (n, len(qs), 2))
        zeros = mx.zeros((n, len(qs)), mx.float32)
        coords, vis, _ = self.refine(levels, sup, coords, zeros, zeros)
        tracks = coords[:, :nq] * STRIDE / mx.array(sc)
        visibility = _calibrate(mx.sigmoid(vis[:, :nq]), THRESHOLD[False])
        i = mx.arange(nq)
        qfm = mx.array(qf[:nq].astype(np.int32))
        tracks[qfm, i] = mx.array(q[:, 1:])
        visibility[qfm, i] = 1.0
        return tracks, visibility

    def _online(
        self, frames: Callable[[int], mx.array], n: int, size: tuple[int, int], q: np.ndarray, sc: np.ndarray
    ) -> tuple[mx.array, mx.array]:
        """`CoTrackerOnlinePredictor` over the whole video, steps of `window_len // 2` frames."""
        win = self.win
        step = win // 2
        nq = len(q)
        qf = q[:, 0].astype(np.int64)
        qxy_np = (q[:, 1:] * sc / STRIDE).astype(np.float32)
        qxy = mx.array(qxy_np)
        coords_p = mx.zeros((n, nq, 2), mx.float32)
        vis_p, conf_p = mx.zeros((n, nq), mx.float32), mx.zeros((n, nq), mx.float32)
        sup: list[mx.array] = []  # per level [Q, 128, 49]; zero until the query's frame was reached
        cache: list[mx.array] = []  # the previous window's last `step` frames of levels (copies, not views)
        for ind in range(0, max(n - step, 1), step):
            end = min(n, ind + win)
            start = ind + step if ind else ind  # frames before `start` are in the previous window
            new = self.encode(frames, start, end, size)
            levels = [mx.concatenate([c, f]) for c, f in zip(cache, new, strict=True)] if ind else new
            new = []
            full = levels
            pad = win - (end - ind)
            if pad:  # upstream repeats the last frame
                levels = [
                    mx.concatenate([f, mx.tile(f[-h * w :], (pad, 1))])
                    for f, (h, w) in zip(levels, self.shapes, strict=True)
                ]
            # upstream: a query's support features come from the first window that contains its frame
            enter = np.flatnonzero((qf >= (ind + step if ind else 0)) & (qf < ind + win))
            if not sup:
                sup = [mx.zeros((nq, 128, TAPS), self.dt) for _ in range(LEVELS)]
            if len(enter):
                e = mx.array(enter.astype(np.int32))
                got = self.support(levels, mx.array((qf[enter] - ind).clip(0, win - 1).astype(np.int32)), qxy[e])
                for i, s in enumerate(got):
                    sup[i][e] = s
            coords = mx.broadcast_to(qxy[None], (win, nq, 2))
            vis = mx.zeros((win, nq), mx.float32)
            conf = mx.zeros((win, nq), mx.float32)
            if ind:  # the previous window's tracks on the shared frames, for queries that started there
                ov = win - step
                copy = mx.array(qf < ind + ov)[None]

                def ext(t: mx.array, ov: int = ov) -> mx.array:
                    return mx.concatenate([t, mx.broadcast_to(t[-1:], (win - ov, *t.shape[1:]))])

                coords = mx.where(copy[..., None], ext(coords_p[ind : ind + ov] / STRIDE), coords)
                vis = mx.where(copy, ext(vis_p[ind : ind + ov]), vis)
                conf = mx.where(copy, ext(conf_p[ind : ind + ov]), conf)
            coords, vis, conf = self.refine(levels, sup, coords, vis, conf)
            m = end - ind
            coords_p[ind:end], vis_p[ind:end], conf_p[ind:end] = coords[:m] * STRIDE, vis[:m], conf[:m]
            # only the last `step` frames carry over: copy them so that the window's levels are freed during the
            # next window's encoder
            cache = [mx.contiguous(f[-step * h * w :]) for f, (h, w) in zip(full, self.shapes, strict=True)]
            mx.eval(coords_p, vis_p, conf_p, sup, cache)
            levels = full = []
        visibility = _calibrate(mx.sigmoid(vis_p) * mx.sigmoid(conf_p), THRESHOLD[True])
        return coords_p / mx.array(sc), visibility
