"""MiDaS v3.1 DPT-BEiT-L on Apple MLX: the BEiT trunk with relative position bias and the DPT decoder, channels-last.

The maths of `DPTDepthModel` for a normalised `[B, 3, h, w]` image (both sides multiples of 16): the decoder features
ZoeDepth hooks (`Engine.features`) and the network output after the head's ReLU (`Engine.__call__`), `HEAD_SCALE` x the
inverse depth of the torch network.

Prepared once, at conversion (exact in real arithmetic, done in float64, stored float32):
- the trunk: LayerScale folded into the projections, q / v bias packed with a zero k bias, the patch embedding as one
  matmul, and the readout's `Linear(2 K -> K)` split into its token and class-token halves.
- the relative position tables stay as the checkpoint has them (`rel.<i>`, float32, host): MiDaS resamples them
  bilinearly to the run's window, which `Engine.bias` does in NumPy once per window size.
- the decoder as `shared/depth_anything_v2/mlx_net.head_params` (it is the same DPT: 1x1 projection folded into the
  transposed convolution after it, a pixel shuffle) with `HEAD_SCALE` folded into the head (see `scale_head`).

float16: weights and activations fp16 (LayerNorm statistics and the attention's softmax in fp32 inside MLX's kernels);
the 1-channel output convolution and what follows run in fp32.
"""

from __future__ import annotations

import functools
import math
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import mlx as mlx_core
from fastforks._core.mlx import mx
from fastforks._core.np_checkpoint import f64, np32
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.mlx_port import tap
from fastforks.shared.mlx_vit import gelu, patches

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    Resize = Callable[[mx.array, int, int], mx.array]

LAYOUT = "v1"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
PATCH = 16
HEADS = 16
HOOKS = (6, 12, 18, 24)  # 1-based blocks whose outputs the decoder reads
EPS = 1e-6  # the blocks' LayerNorm
HEAD_SCALE = 2.0**-4  # `fastforks.shared.midas_beit.HEAD_SCALE`: folded into the head so fp16 activations stay finite
IDENTITY_LEVEL = 2  # the decoder level whose resize layer is the identity (0 / 1: transposed, 3: stride-2 convolution)
SHUFFLE = (4, 2)  # stride (= kernel) of the transposed convolutions of the two finest levels
TABLES = 4  # position-bias sets kept (one per window size, least recently used dropped)


def prepare(state: dict[str, Any], prefix: str = "") -> dict[str, mx.array]:
    """Checkpoint tensors (MiDaS names, `prefix` + key) -> the float32 arrays of `Engine`; takes them out of `state`."""

    def take(k: str) -> np.ndarray:
        return np32(state.pop(prefix + k))

    out: dict[str, mx.array] = {}

    def put(k: str, v: np.ndarray) -> None:
        out[k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    m = "pretrained.model."
    put("patch.weight", take(m + "patch_embed.proj.weight").transpose(2, 3, 1, 0).reshape(PATCH * PATCH * 3, -1))
    put("patch.bias", take(m + "patch_embed.proj.bias"))
    put("cls", take(m + "cls_token")[0])
    depth = 1 + max(int(k.removeprefix(prefix).split(".")[3]) for k in state if k.startswith(prefix + m + "blocks."))
    for i in range(depth):
        b, s = f"blocks.{i}.", f"{m}blocks.{i}."
        for n in ("norm1", "norm2"):
            put(f"{b}{n}.weight", take(f"{s}{n}.weight"))
            put(f"{b}{n}.bias", take(f"{s}{n}.bias"))
        g1, g2 = take(s + "gamma_1"), take(s + "gamma_2")
        q, v = take(s + "attn.q_bias"), take(s + "attn.v_bias")
        put(b + "qkv.weight", take(s + "attn.qkv.weight").T)
        put(b + "qkv.bias", np.concatenate([q, np.zeros_like(q), v]))
        put(b + "proj.weight", take(s + "attn.proj.weight").T * g1)
        put(b + "proj.bias", take(s + "attn.proj.bias") * g1)
        put(b + "fc1.weight", take(s + "mlp.fc1.weight").T)
        put(b + "fc1.bias", take(s + "mlp.fc1.bias"))
        put(b + "fc2.weight", take(s + "mlp.fc2.weight").T * g2)
        put(b + "fc2.bias", take(s + "mlp.fc2.bias") * g2)
        put(f"rel.{i}", take(s + "attn.relative_position_bias_table"))
        state.pop(prefix + s + "attn.relative_position_index", None)
    for i in range(4):
        a = f"pretrained.act_postprocess{i + 1}."
        w, bias = take(a + "0.project.0.weight"), take(a + "0.project.0.bias")  # [K, 2 K]: token half, class half
        k = w.shape[0]
        put(f"readout.{i}.tok", w[:, :k].T)
        put(f"readout.{i}.cls", w[:, k:].T)
        put(f"readout.{i}.bias", bias)
    state.pop(prefix + m + "fc_norm.weight", None)
    state.pop(prefix + m + "fc_norm.bias", None)
    state.pop(prefix + m + "head.weight", None)
    state.pop(prefix + m + "head.bias", None)
    out.update(_head(state, prefix))
    return out


def _head(state: dict[str, torch.Tensor], prefix: str) -> dict[str, mx.array]:
    """The decoder's arrays: MiDaS's names mapped onto `head_params`' (DPT head of Depth Anything V2)."""
    names: dict[str, str] = {}
    for i in range(4):
        a = f"pretrained.act_postprocess{i + 1}."
        for kind in ("weight", "bias"):
            names[f"{a}3.{kind}"] = f"projects.{i}.{kind}"
            if i != IDENTITY_LEVEL:
                names[f"{a}4.{kind}"] = f"resize_layers.{i}.{kind}"
        names[f"scratch.layer{i + 1}_rn.weight"] = f"scratch.layer{i + 1}_rn.weight"
    for key in [k for k in state if k.startswith(prefix + "scratch.refinenet")]:
        names[key.removeprefix(prefix)] = key.removeprefix(prefix)
    for src, dst in (("0", "output_conv1"), ("2", "output_conv2.0"), ("4", "output_conv2.2")):
        for kind in ("weight", "bias"):
            names[f"scratch.output_conv.{src}.{kind}"] = f"scratch.{dst}.{kind}"
    mapped = {"depth_head." + dst: state.pop(prefix + src) for src, dst in names.items()}
    mapped["depth_head.scratch.output_conv1.weight"] = mapped["depth_head.scratch.output_conv1.weight"] * HEAD_SCALE
    for k in ("scratch.output_conv1.bias", "scratch.output_conv2.0.bias", "scratch.output_conv2.2.bias"):
        mapped["depth_head." + k] = mapped["depth_head." + k] * HEAD_SCALE
    return _head_params(mapped)


def _head_params(  # noqa: C901 - the head's layers in sequence
    state: dict[str, torch.Tensor], src: str = "depth_head.", dst: str = "head.", *, outputs: bool = True
) -> dict[str, mx.array]:
    """The DPT head's float32 arrays (`dst` prefix) from the `src`-prefixed tensors of `state` (popped).

    `outputs` False: a fusion-only head (no `output_conv1/2`: a stereo network's feature decoder).
    """
    out: dict[str, mx.array] = {}

    def take(k: str) -> np.ndarray:
        return f64(state.pop(src + k))

    def put(k: str, v: np.ndarray) -> None:
        out[dst + k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    def conv(to: str, frm: str, *, bias: bool = True) -> None:
        put(to + ".weight", take(frm + ".weight").transpose(0, 2, 3, 1))
        if bias:
            put(to + ".bias", take(frm + ".bias"))

    for i in range(4):
        w, b = take(f"projects.{i}.weight")[:, :, 0, 0], take(f"projects.{i}.bias")  # [C, K], [C]
        if i < len(SHUFFLE):  # transposed convolution [C, O, k, k] after the projection: one matmul to (a, b, o)
            wd, bd = take(f"resize_layers.{i}.weight"), take(f"resize_layers.{i}.bias")
            k = SHUFFLE[i]
            put(f"proj{i}.weight", np.einsum("ci,coab->iabo", w, wd).reshape(w.shape[1], -1))
            put(f"proj{i}.bias", (np.einsum("c,coab->abo", b, wd) + bd).reshape(k * k * wd.shape[1]))
        else:
            put(f"proj{i}.weight", w.T)
            put(f"proj{i}.bias", b)
        conv(f"rn{i}", f"scratch.layer{i + 1}_rn", bias=False)
    conv("down", "resize_layers.3")
    for i in range(4):
        base = f"scratch.refinenet{i + 1}."
        for u in (1, 2):
            for c in (1, 2):  # the coarsest block's unit 1 has no input: converted, unused (as upstream)
                conv(f"fuse{i}.unit{u}.conv{c}", f"{base}resConfUnit{u}.conv{c}")
        w = take(base + "out_conv.weight")[:, :, 0, 0]
        put(f"fuse{i}.out.weight", w.T)
        put(f"fuse{i}.out.bias", take(base + "out_conv.bias"))
    if outputs:
        conv("out1", "scratch.output_conv1")
        conv("out2", "scratch.output_conv2.0")
        put("out3.weight", take("scratch.output_conv2.2.weight")[:, :, 0, 0].T)
        put("out3.bias", take("scratch.output_conv2.2.bias"))
    return out


def _lerp_axis(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear (`align_corners=True`) taps of one axis: `(i0, i1, weight of i1)`, as torch computes them (fp32)."""
    scale = np.float32((n_in - 1) / (n_out - 1)) if n_out > 1 else np.float32(0)
    src = np.arange(n_out, dtype=np.float32) * scale
    i0 = np.minimum(np.floor(src).astype(np.int32), n_in - 1)
    return i0, np.minimum(i0 + 1, n_in - 1), (src - i0).astype(np.float32)


def _levels(p: dict[str, mx.array], feats: list[mx.array], h0: int, w0: int, pre: str = "head.") -> list[mx.array]:
    """Normed patch tokens `[B, h0 * w0, K]` of the four layers -> the `layerN_rn` maps (1/4 .. 1/32 of the grid)."""
    b = feats[0].shape[0]
    maps = []
    for i, t in enumerate(feats):
        y = mx.addmm(p[f"{pre}proj{i}.bias"], t, p[f"{pre}proj{i}.weight"])
        if i < len(SHUFFLE):
            k = SHUFFLE[i]
            y = y.reshape(b, h0, w0, k, k, -1).transpose(0, 1, 3, 2, 4, 5).reshape(b, h0 * k, w0 * k, -1)
        else:
            y = y.reshape(b, h0, w0, -1)
        if i == len(feats) - 1:
            y = _conv(p, pre + "down", y, stride=2)
        maps.append(tap(f"scratch.layer{i + 1}_rn", _conv(p, f"{pre}rn{i}", tap(f"resize_layers.{i}", y))))
    return maps


def fp32(k: str) -> bool:
    """Parameters the conversion cache stores float32 whatever the run dtype: the host tables and the output layer."""
    return k.startswith("rel.") or k in ("head.out3.weight", "head.out3.bias")


def rel_index(gh: int, gw: int) -> np.ndarray:
    """`gen_relative_position_index((gh, gw))` flattened: `[(1 + gh * gw) ** 2]` rows of the bias table, int32."""
    n = gh * gw
    ys, xs = np.divmod(np.arange(n), gw)
    dy = ys[:, None] - ys[None, :] + gh - 1
    dx = xs[:, None] - xs[None, :] + gw - 1
    num = (2 * gh - 1) * (2 * gw - 1) + 3
    idx = np.zeros((n + 1, n + 1), dtype=np.int64)
    idx[1:, 1:] = dy * (2 * gw - 1) + dx
    idx[0, :] = num - 3
    idx[:, 0] = num - 2
    idx[0, 0] = num - 1
    return idx.reshape(-1).astype(np.int32)


def _taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`F.interpolate(mode="bilinear", align_corners=False)` taps of one axis: `(i0, i1, weight of i1)` (float32)."""
    scale = np.float32(n_in / n_out)
    src = np.maximum((np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * scale - np.float32(0.5), 0)
    i0 = np.minimum(np.floor(src).astype(np.int64), n_in - 1)
    return i0, np.minimum(i0 + 1, n_in - 1), (src - i0).astype(np.float32)


def resample_table(table: np.ndarray, window: tuple[int, int], gh: int, gw: int) -> np.ndarray:
    """MiDaS's `_get_rel_pos_bias` table for a `gh x gw` window: `[heads, (2 gh - 1) * (2 gw - 1) + 3]` float32.

    `table`: the checkpoint's `[(2 wh - 1) * (2 ww - 1) + 3, heads]` for its `window`.
    """
    oh, ow = 2 * window[0] - 1, 2 * window[1] - 1
    nh, nw = 2 * gh - 1, 2 * gw - 1
    sub = table[: oh * ow].reshape(oh, ow, -1)
    if (nh, nw) != (oh, ow):
        for axis, (n_in, n_out) in enumerate(((oh, nh), (ow, nw))):
            i0, i1, t = _taps(n_in, n_out)
            shape = [1, 1, 1]
            shape[axis] = n_out
            a = np.take(sub, i0, axis=axis)
            sub = a + (np.take(sub, i1, axis=axis) - a) * t.reshape(shape)
    return np.concatenate([sub.reshape(nh * nw, -1), table[oh * ow :]]).T.astype(np.float32)


def _conv(p: dict[str, mx.array], k: str, x: mx.array, stride: int = 1) -> mx.array:
    y = mx.conv2d(x, p[k + ".weight"], stride=stride, padding=1)
    return y + p[k + ".bias"] if k + ".bias" in p else y


def _unit(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """`ResidualConvUnit_custom`: x + conv2(relu(conv1(relu(x))))."""
    y = _conv(p, k + ".conv1", mx.maximum(x, 0))
    return x + _conv(p, k + ".conv2", mx.maximum(y, 0))


def _fuse(  # noqa: PLR0913, PLR0917 - the block's pieces
    p: dict[str, mx.array], k: str, x: mx.array, skip: mx.array | None, size: tuple[int, int], up: Resize
) -> mx.array:
    """`FeatureFusionBlock_custom`: (x + unit1(skip)) -> unit2 -> bilinear resize -> 1x1 convolution (run before it).

    The 1x1 convolution commutes with the resize (both linear, on different axes, the interpolation weights sum to
    1), and runs on a quarter of the pixels.
    """
    if skip is not None:
        x = x + _unit(p, k + ".unit1", skip)
    x = _unit(p, k + ".unit2", x)
    return up(mx.addmm(p[k + ".out.bias"], x, p[k + ".out.weight"]), *size)


@functools.lru_cache(maxsize=64)
def _lerp_matrix(n_in: int, n_out: int) -> np.ndarray:
    """The `[n_out, n_in]` matrix of one axis of `F.interpolate(mode="bilinear", align_corners=True)`."""
    i0, i1, t = _lerp_axis(n_in, n_out)
    m = np.zeros((n_out, n_in), np.float32)
    rows = np.arange(n_out)
    np.add.at(m, (rows, i0), 1 - t)
    np.add.at(m, (rows, i1), t)
    return m


def resize(x: mx.array, h: int, w: int) -> mx.array:
    """`F.interpolate(mode="bilinear", align_corners=True)` of `[B, H, W, C]` to `[B, h, w, C]`: one product per axis.

    A product with the interpolation matrix writes each axis once; the two gathers and their blend of the gather resize
    keep five full-size temporaries alive (the head's upsampling to 512 x 736 x 128 was 700 MB of them).
    """
    b, h0, w0, c = x.shape
    if h != h0:
        x = (mx.array(_lerp_matrix(h0, h)).astype(x.dtype) @ x.reshape(b, h0, w0 * c)).reshape(b, h, w0, c)
    if w != w0:
        x = (mx.array(_lerp_matrix(w0, w)).astype(x.dtype) @ x.reshape(b * h, w0, c)).reshape(b, h, w, c)
    return x


def decoder(p: dict[str, mx.array], feats: list[mx.array], gh: int, gw: int, *, up: Resize = resize) -> list[mx.array]:
    """Readout tokens `[B, gh * gw, K]` of the hooked blocks -> `[out_conv, layer4_rn, path_4, path_3, path_2, path_1]`.

    NHWC maps; `out_conv` is the head's 32-channel ReLU output (`HEAD_SCALE` x upstream's), before the last 1x1.
    """
    maps = _levels(p, feats, gh, gw)
    mx.eval(maps)
    size = [(m.shape[1], m.shape[2]) for m in maps]
    p4 = tap("refinenet4", _fuse(p, "head.fuse3", maps[3], None, size[2], up))
    p3 = tap("refinenet3", _fuse(p, "head.fuse2", p4, maps[2], size[1], up))
    p2 = tap("refinenet2", _fuse(p, "head.fuse1", p3, maps[1], size[0], up))
    mx.eval(p4, p3, p2)
    p1 = tap("refinenet1", _fuse(p, "head.fuse0", p2, maps[0], (2 * size[0][0], 2 * size[0][1]), up))
    mx.eval(p1)
    y = up(tap("output_conv.0", _conv(p, "head.out1", p1)), 2 * p1.shape[1], 2 * p1.shape[2])
    out_conv = mx.maximum(_conv(p, "head.out2", y), 0)
    return [out_conv, maps[3], p4, p3, p2, p1]


def depth(p: dict[str, mx.array], out_conv: mx.array) -> mx.array:
    """The 32-channel `out_conv` map -> float32 `[B, h, w]`: the last 1x1 convolution and ReLU."""
    x = out_conv.astype(mx.float32) @ p["head.out3.weight"] + p["head.out3.bias"]
    return mx.maximum(x, 0)[..., 0]


def _block(p: dict[str, mx.array], i: int, x: mx.array, table: mx.array, index: mx.array) -> mx.array:
    """BEiT block `i` on tokens `[B, N, C]`; `table`: its `[heads, T]` bias table, `index`: `rel_index` (flat)."""
    b = f"blocks.{i}."
    bs, n, c = x.shape
    d = c // HEADS
    h = auto_layer_norm(x, p[b + "norm1.weight"], p[b + "norm1.bias"], EPS).astype(p[b + "qkv.weight"].dtype)
    qkv = mx.addmm(p[b + "qkv.bias"], h, p[b + "qkv.weight"]).reshape(bs, n, 3, HEADS, d).transpose(2, 0, 3, 1, 4)
    mask = mx.take(table, index, axis=1).reshape(1, HEADS, n, n)
    o = mlx_core.attention(qkv[0], qkv[1], qkv[2], scale=d**-0.5, mask=mask)
    x = x + mx.addmm(p[b + "proj.bias"], o.transpose(0, 2, 1, 3).reshape(bs, n, c), p[b + "proj.weight"])
    h = auto_layer_norm(x, p[b + "norm2.weight"], p[b + "norm2.bias"], EPS).astype(p[b + "proj.weight"].dtype)
    h = gelu(mx.addmm(p[b + "fc1.bias"], h, p[b + "fc1.weight"]))
    return x + mx.addmm(p[b + "fc2.bias"], h, p[b + "fc2.weight"])


class Engine:
    """The MLX network of one loaded model: converted weights, bias tables per window size and the forward."""

    def __init__(self, p32: dict[str, mx.array], dtype: str) -> None:
        """Cast the float32 parameters of `prepare` (`p32`, emptied) to the run dtype."""
        self.dtype = getattr(mx, dtype)
        self.rel = [np.array(p32.pop(k)) for k in sorted((k for k in p32 if k.startswith("rel.")), key=_order)]
        side = (math.isqrt(self.rel[0].shape[0] - 3) + 1) // 2  # the checkpoint's window: (2 side - 1) ** 2 + 3 rows
        self.window = (side, side)
        self.p = {k: v if fp32(k) else v.astype(self.dtype) for k, v in p32.items()}
        p32.clear()
        mx.eval(self.p)
        self.depth = len(self.rel)
        self.biases: OrderedDict[tuple[int, int], tuple[mx.array, list[mx.array]]] = OrderedDict()

    def bias(self, gh: int, gw: int) -> tuple[mx.array, list[mx.array]]:
        """`(index, tables)` of a `gh x gw` window: the flat `rel_index`, a `[heads, T]` table per block."""
        key = (gh, gw)
        if key not in self.biases:
            tables = [mx.array(resample_table(t, self.window, gh, gw)).astype(self.dtype) for t in self.rel]
            entry = (mx.array(rel_index(gh, gw)), tables)
            mx.eval(entry)
            self.biases[key] = entry
            while len(self.biases) > TABLES:
                self.biases.popitem(last=False)
        self.biases.move_to_end(key)
        return self.biases[key]

    def tokens(self, x: mx.array) -> list[mx.array]:
        """Normalised `[B, 3, h, w]` -> the readout tokens `[B, gh * gw, K]` of the hooked blocks (after GELU)."""
        p = self.p
        bs, gh, gw = x.shape[0], x.shape[2] // PATCH, x.shape[3] // PATCH
        index, tables = self.bias(gh, gw)
        t = patches(x.astype(self.dtype), PATCH) @ p["patch.weight"] + p["patch.bias"]
        t = mx.concatenate([mx.broadcast_to(p["cls"], (bs, 1, p["cls"].shape[-1])), t], axis=1)
        hs: list[mx.array] = []
        prev = None
        for i in range(self.depth):
            if i + 1 > HOOKS[-1]:
                break
            t = tap(f"blocks.{i}", _block(p, i, t, tables[i], index))
            mx.async_eval(
                t
            )  # one block in flight while the next one's graph is built; only two blocks' activations alive
            if prev is not None:
                mx.eval(prev)
            prev = t
            if i + 1 in HOOKS:
                hs.append(t)
        return [
            gelu(h[:, 1:] @ p[f"readout.{j}.tok"] + (h[:, :1] @ p[f"readout.{j}.cls"] + p[f"readout.{j}.bias"]))
            for j, h in enumerate(hs)
        ]

    def features(self, x: mx.array) -> list[mx.array]:
        """Normalised `[B, 3, h, w]` -> `decoder`'s `[out_conv, layer4_rn, path_4 .. path_1]` (lazy, run dtype)."""
        return decoder(self.p, self.tokens(x), x.shape[2] // PATCH, x.shape[3] // PATCH)

    def __call__(self, x: mx.array) -> mx.array:
        """Normalised `[B, 3, h, w]` -> float32 `[B, h, w]`, `HEAD_SCALE` x the inverse depth (lazy)."""
        return depth(self.p, self.features(x)[0])


def _order(k: str) -> int:
    return int(k.split(".")[1])


def scale_back(d: mx.array) -> mx.array:
    """The network output without `HEAD_SCALE` (a power of two: exact in float32)."""
    return d * (1 / HEAD_SCALE)


__all__ = ["HEAD_SCALE", "LAYOUT", "PATCH", "Engine", "decoder", "depth", "fp32", "prepare", "resize", "scale_back"]
