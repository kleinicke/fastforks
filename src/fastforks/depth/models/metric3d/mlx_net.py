"""Metric3D v2 on Apple MLX: the DINOv2-reg ViT-L (`fastforks.shared.mlx_vit`) and the RAFT depth / normal decoder.

The maths of `_Metric3D` (`vit.raft5.large`) for a network-size, normalised `[B, 3, 616, 1064]` image (both sides
multiples of 14), channels last. `Engine.__call__` returns the maps `[B, 616, 1064, 5]` in float32: depth (clamped to
[0.1, 200]), confidence and the unit normal's three components.

- The encoder is `mlx_vit.dinov2_params` (LayerScale folded) with four register tokens; the final-normed tokens feed all
  four decoder inputs (`multi_output` off).
- Prepared once, at conversion (float64, stored float32): the four read-outs' patch and learned-token projections as two
  concatenated matrices (the decoder's inputs are one tensor, so one matmul serves all four); the transposed 2 x 2
  convolution as a matmul and a pixel shuffle (stride = kernel: no overlap); the 3.5x nearest read-out's 1x1 projection
  runs on the token grid, before the replication (they commute); a depth and a normal head's first 3 x 3 convolutions as
  one (same input); each GRU's update and reset convolutions as one; the context encoder's first convolutions (and
  the shortcut's 1x1) of its hidden and context branches as one; the mask head's `0.25` folded into its last layer.
- The decoder's bilinear resizes (`align_corners=True`) are `graph_mlx`'s kernel: float32 taps, one rounding. The 1x1
  convolutions that follow an upsampling run before it, on a quarter of the pixels.
- Only the last of the eight iterations needs the mask and the upsampling (the others feed back the low-resolution
  flow), as the CUDA runners do; the flow state is float32 (upstream's `coords1`).
"""

from __future__ import annotations

import functools
import math
from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx
from fastforks._core.np_checkpoint import f64
from fastforks.kernels.graph_mlx.ops import auto_layer_norm, bilinear, bilinear_nhwc
from fastforks.shared.mlx_port import tap
from fastforks.shared.mlx_vit import Stepped, depth_of, dinov2_params, dinov2_table, gelu, patches

if TYPE_CHECKING:
    import torch

LAYOUT = "v1"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
PATCH = 14
HEADS = 16
EPS = 1e-6  # the ViT's LayerNorms
LN_EPS = 1e-5  # the context encoder's `LayerNorm2d`
CHANNELS = 1024
TOKENS = 5  # class token and four register tokens
BINS = 256
ITERS = 8
FACTOR = 4  # the convex upsampling
NEAR = 3.5  # the finest read-out's nearest-neighbour replication
LO, HI, SCALE = 0.1, 200.0, 100.0  # depth_normalize and `regress_scale`
KAPPA = 0.01
HOST = ("pos.cls", "pos.grid", "patch.bias")  # float32 host arrays for the position table
FP32_DECODER: tuple[str, ...] = ()  # decoder parameter prefixes kept float32 in a float16 run
TABLES = 4


def fp32(k: str) -> bool:
    """Parameters the conversion cache stores float32 whatever the run dtype."""
    return k in HOST or k == "d.anchors" or k.startswith(FP32_DECODER)


def _anchors() -> np.ndarray:
    """`exp(linspace(log 0.1, log 200, 256))` in float32, as torch computes it."""
    start, end = np.float32(math.log(LO)), np.float32(math.log(HI))
    step = (end - start) / np.float32(BINS - 1)
    i = np.arange(BINS, dtype=np.float32)
    return np.exp(np.where(i < BINS // 2, start + step * i, end - step * (BINS - 1 - i)).astype(np.float32))


def prepare(state: dict[str, torch.Tensor]) -> dict[str, mx.array]:  # noqa: C901, PLR0915 - the network's layers in sequence
    """Checkpoint tensors (`depth_model.` stripped) -> the float32 arrays of `Engine`; takes them out of `state`."""
    vit: dict[str, torch.Tensor] = {}
    for k in [k for k in state if k.startswith("encoder.")]:
        name = k.removeprefix("encoder.")
        vit[name.replace("blocks.0.", "blocks.", 1) if name.startswith("blocks.0.") else name] = state.pop(k)
    out = dinov2_params(vit, PATCH)

    def take(k: str) -> np.ndarray:
        return f64(state.pop("decoder." + k))

    def put(k: str, v: np.ndarray) -> None:
        out["d." + k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    def conv(dst: str, *src: str, scale: float = 1.0) -> None:
        """3 x 3 convolution(s) (several: output channels concatenated) as `[O, 3, 3, I]`."""
        put(dst + ".w", np.concatenate([take(s + ".weight") for s in src]).transpose(0, 2, 3, 1) * scale)
        put(dst + ".b", np.concatenate([take(s + ".bias") for s in src]) * scale)

    def mat(dst: str, *src: str, scale: float = 1.0) -> None:
        """1x1 convolution(s) as an `[in, out]` matrix."""
        put(dst + ".w", np.concatenate([take(s + ".weight")[:, :, 0, 0].T for s in src], axis=1) * scale)
        put(dst + ".b", np.concatenate([take(s + ".bias") for s in src]) * scale)

    t = "token2feature."
    put("rd.wp", np.concatenate([take(f"{t}read_{r}.readoper.project_patch.weight").T for r in range(4)], axis=1))
    put("rd.bp", np.concatenate([take(f"{t}read_{r}.readoper.project_patch.bias") for r in range(4)]))
    put("rd.wl", np.concatenate([take(f"{t}read_{r}.readoper.project_learn.weight").T for r in range(4)], axis=1))
    wd = take(t + "read_1.sample.weight")  # [in, out, 2, 2]
    put("rd.up.w", wd.transpose(0, 2, 3, 1).reshape(wd.shape[0], -1))  # columns (a, b, out)
    put("rd.up.b", np.tile(take(t + "read_1.sample.bias"), 4))
    mat("rd.p0", t + "read_0.sample.0")

    for name, up in (("u3", "upconv_3"), ("u2", "upconv_2"), ("u1", "upconv_1")):
        base = f"decoder_mono.{up}."
        for way in ("trunk", "branch"):
            if f"decoder.{base}way_{way}.conv1.weight" in state:
                for c in (1, 2):
                    conv(f"{name}.{way}.c{c}", f"{base}way_{way}.conv{c}")
        mat(f"{name}.out", base + "out_conv")

    conv("head.c1", "depth_regressor.0", "normal_predictor.0")  # [256 + 128] outputs, one input
    mat("head.reg", "depth_regressor.2")
    for i in (2, 4, 6):
        mat(f"head.n{i}", f"normal_predictor.{i}")
    put("anchors", _anchors())

    c = "context_feature_encoder."
    for lvl in ("04", "08", "16"):
        for suffix in ("0", "1"):  # branch 0: the hidden state, 1: the context
            b = f"{c}outputs{lvl}.{suffix}."
            for n in (1, 2, 3):
                put(f"ctx{lvl}.{suffix}.n{n}.w", take(f"{b}0.norm{n}.weight"))
                put(f"ctx{lvl}.{suffix}.n{n}.b", take(f"{b}0.norm{n}.bias"))
            conv(f"ctx{lvl}.{suffix}.c2", f"{b}0.conv2")
            conv(f"ctx{lvl}.{suffix}.out", f"{b}1")
            take(f"{b}0.downsample.1.weight")  # the shared `norm3`
            take(f"{b}0.downsample.1.bias")
        conv(f"ctx{lvl}.c1", *(f"{c}outputs{lvl}.{s}.0.conv1" for s in ("0", "1")))
        mat(f"ctx{lvl}.ds", *(f"{c}outputs{lvl}.{s}.0.downsample.0" for s in ("0", "1")))
    for i in range(3):
        conv(f"zqr{i}", f"context_zqr_convs.{i}")

    u = "update_block."
    for g in ("08", "16", "32"):
        conv(f"gru{g}.zr", f"{u}gru{g}.convz", f"{u}gru{g}.convr")
        conv(f"gru{g}.q", f"{u}gru{g}.convq")
    conv("flow.c1", u + "flow_head.conv1d", u + "flow_head.conv1n")
    conv("flow.d", u + "flow_head.conv2d")
    conv("flow.n", u + "flow_head.conv2n")
    conv("mask.c1", u + "mask.0")
    mat("mask.c2", u + "mask.2", scale=0.25)  # upstream scales the mask logits by 0.25
    return out


def _conv(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """3 x 3 convolution (padding 1) in the weights' dtype."""
    w = p[f"d.{k}.w"]
    return mx.conv2d(x.astype(w.dtype), w, padding=1) + p[f"d.{k}.b"]


def _mat(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """1x1 convolution in the weights' dtype."""
    w = p[f"d.{k}.w"]
    return mx.addmm(p[f"d.{k}.b"], x.astype(w.dtype), w)


def _up(x: mx.array, h: int, w: int) -> mx.array:
    """`F.interpolate(x, (h, w), mode="bilinear", align_corners=True)` of `[B, H, W, C]` (float32 taps)."""
    n, m = x.shape[1:3]
    if (n, m) == (h, w):
        return x
    return bilinear_nhwc(x, (h, w), ((n - 1) / (h - 1), (m - 1) / (w - 1)), align=True)


def _pool(x: mx.array) -> mx.array:
    """`F.avg_pool2d(x, 3, stride=2, padding=1)` (the padding counts: divide by 9), summed in float32."""
    h, w = x.shape[1:3]
    oh, ow = (h - 1) // 2 + 1, (w - 1) // 2 + 1
    xp = mx.pad(x.astype(mx.float32), [(0, 0), (1, 1), (1, 1), (0, 0)])
    acc = None
    for a in range(3):
        for b in range(3):
            s = xp[:, a : a + 2 * oh - 1 : 2, b : b + 2 * ow - 1 : 2]
            acc = s if acc is None else acc + s
    return (acc / 9).astype(x.dtype)


@functools.lru_cache(maxsize=4)
def _nearest(n_in: int, n_out: int) -> mx.array:
    """Source index of each output of torch's `nearest` at `scale_factor=NEAR`: `floor(i * f32(1 / NEAR))`."""
    idx = np.floor(np.arange(n_out, dtype=np.float32) * np.float32(1.0 / NEAR)).astype(np.int32)
    return mx.array(np.minimum(idx, n_in - 1))


def _block(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """`ConvBlock`: `relu(x) + conv2(relu(conv1(relu(x))))` (upstream's in-place ReLU also rectifies the skip)."""
    r = mx.maximum(x, 0)
    y = _conv(p, k + ".c1", r)
    return r + _conv(p, k + ".c2", mx.maximum(y, 0))


def _encoder_features(
    p: dict[str, mx.array], tokens: mx.array, h0: int, w0: int
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Normed tokens `[B, 5 + h0 w0, 1024]` -> the four read-outs: 1/14, 1/14, 1/7 and 1/4 (3.5x of the grid) maps."""
    b = tokens.shape[0]
    patch, learned = tokens[:, TOKENS:], tokens[:, :TOKENS].reshape(b, -1)
    y = gelu(mx.addmm(p["d.rd.bp"], patch, p["d.rd.wp"]) + (learned @ p["d.rd.wl"])[:, None])
    g0, g1, g2, g3 = mx.split(y, 4, axis=-1)
    x1 = mx.addmm(p["d.rd.up.b"], g1, p["d.rd.up.w"]).reshape(b, h0, w0, 2, 2, -1)
    x1 = x1.transpose(0, 1, 3, 2, 4, 5).reshape(b, 2 * h0, 2 * w0, -1)
    x0 = _mat(p, "rd.p0", g0).reshape(b, h0, w0, -1)
    x0 = mx.take(mx.take(x0, _nearest(h0, int(h0 * NEAR)), axis=1), _nearest(w0, int(w0 * NEAR)), axis=2)
    return g3.reshape(b, h0, w0, -1), g2.reshape(b, h0, w0, -1), x1, x0


def _decode_features(
    p: dict[str, mx.array], x: mx.array, x2: mx.array, x1: mx.array, size: tuple[int, int]
) -> mx.array:
    """`DecoderFeature`: the DPT-style fusion of the read-outs to the 1/4 map (258 channels)."""
    x = _mat(p, "u3.out", _block(p, "u3.trunk", x))
    x = x + _block(p, "u2.branch", x2)
    x = _mat(p, "u2.out", _block(p, "u2.trunk", x))  # the 1x1 before the resize: they commute
    x = _up(x, x1.shape[1], x1.shape[2])
    x = x + _block(p, "u1.branch", x1)
    x = _mat(p, "u1.out", _block(p, "u1.trunk", x))
    return _up(x, *size)


def _layer_norm(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    return auto_layer_norm(x, p[f"d.{k}.w"], p[f"d.{k}.b"], LN_EPS)


def _context(p: dict[str, mx.array], lvl: str, x: mx.array) -> tuple[mx.array, mx.array]:
    """One level of `ContextFeatureEncoder`: (hidden, context) branches, each a `ResidualBlock` and a 3 x 3 conv."""
    y = _conv(p, f"ctx{lvl}.c1", x)
    skip = _mat(p, f"ctx{lvl}.ds", x)
    c = y.shape[-1] // 2
    outs = []
    for i, suffix in enumerate("01"):
        s = slice(i * c, (i + 1) * c)
        k = f"ctx{lvl}.{suffix}"
        v = mx.maximum(_layer_norm(p, k + ".n1", y[..., s]), 0)
        v = mx.maximum(_layer_norm(p, k + ".n2", _conv(p, k + ".c2", v)), 0)
        v = mx.maximum(_layer_norm(p, k + ".n3", skip[..., s]) + v, 0)
        outs.append(_conv(p, k + ".out", v))
    return outs[0], outs[1]


def _gru(p: dict[str, mx.array], g: str, h: mx.array, c: tuple[mx.array, mx.array], *xs: mx.array) -> mx.array:
    """`ConvGRU` with the context terms `c` = (z and r, q) added before the gates."""
    dt = h.dtype
    xs = tuple(x.astype(dt) for x in xs)
    zr = mx.sigmoid(_conv(p, f"gru{g}.zr", mx.concatenate([h, *xs], axis=-1)) + c[0])
    z, r = mx.split(zr, 2, axis=-1)
    q = mx.tanh(_conv(p, f"gru{g}.q", mx.concatenate([r * h, *xs], axis=-1)) + c[1])
    return tap(f"decoder.update_block.gru{g}", (1 - z) * h + z * q)


def _flow_head(p: dict[str, mx.array], h: mx.array) -> mx.array:
    """`FlowHead`: the depth / confidence and the normal's update, `[B, H, W, 6]`."""
    y = mx.maximum(_conv(p, "flow.c1", h), 0)
    d, n = mx.split(y, 2, axis=-1)
    return tap(
        "decoder.update_block.flow_head", mx.concatenate([_conv(p, "flow.d", d), _conv(p, "flow.n", n)], axis=-1)
    )


def _normalise(n: mx.array) -> mx.array:
    """`norm_normalize` of `[..., 4]` float32 (x, y, z, kappa): unit xyz and `elu(kappa) + 1 + 0.01`."""
    xyz = n[..., :3]
    norm = mx.sqrt(mx.sum(xyz * xyz, axis=-1, keepdims=True)) + 1e-10
    k = n[..., 3:]
    return mx.concatenate([xyz / norm, mx.where(k > 0, k, mx.expm1(k)) + 1.0 + KAPPA], axis=-1)


def _convex(flow: mx.array, mask: mx.array) -> mx.array:
    """`upsample_flow`: the softmax-weighted 3 x 3 neighbourhood of each coarse pixel, `[B, 4 H, 4 W, D]` float32."""
    b, h, w, d = flow.shape
    m = mx.softmax(mask.astype(mx.float32).reshape(b, h, w, 9, FACTOR * FACTOR), axis=3, precise=True)
    fp = mx.pad(flow, [(0, 0), (1, 1), (1, 1), (0, 0)])
    near = mx.stack([fp[:, i : i + h, j : j + w] for i in range(3) for j in range(3)], axis=3)  # [B, h, w, 9, D]
    up = (m.swapaxes(3, 4) @ near).reshape(b, h, w, FACTOR, FACTOR, d)
    return up.transpose(0, 1, 3, 2, 4, 5).reshape(b, FACTOR * h, FACTOR * w, d)


def _start(p: dict[str, mx.array], ref: mx.array) -> mx.array:
    """The 1/4 map's depth / normal heads: the initial flow `[B, h, w, 6]` float32 (depth, conf, normal, kappa)."""
    fm = ref[..., :-2]
    h = mx.maximum(_conv(p, "head.c1", fm), 0)
    hd, hn = h[..., :BINS], h[..., BINS:]
    prob = mx.softmax(_mat(p, "head.reg", hd).astype(mx.float32), axis=-1, precise=True)
    d = prob @ p["d.anchors"]
    depth = (mx.clip(d, LO, HI) - HI) / SCALE
    for i in (2, 4):
        hn = mx.maximum(_mat(p, f"head.n{i}", hn), 0)
    normal = _mat(p, "head.n6", hn).astype(mx.float32)
    conf = ref[..., -2:].astype(mx.float32)  # depth confidence, normal confidence (kappa)
    return mx.concatenate(
        [depth[..., None], conf[..., :1], _normalise(mx.concatenate([normal, conf[..., 1:]], -1))], -1
    )


def _update(
    p: dict[str, mx.array], net: list[mx.array], inp: list[tuple[mx.array, mx.array]], flow: mx.array
) -> tuple[list[mx.array], mx.array]:
    """One iteration of the multi-resolution GRU (`BasicMultiUpdateBlock`, slow-fast): hidden states, new flow."""
    n0, n1, n2 = net
    s1, s0 = n1.shape[1:3], n0.shape[1:3]
    n2 = _gru(p, "32", n2, inp[2], _pool(n1))
    n2 = _gru(p, "32", n2, inp[2], _pool(n1))
    n1 = _gru(p, "16", n1, inp[1], _up(_pool(n0), *s1), _up(n2, *s1))
    n2 = _gru(p, "32", n2, inp[2], _pool(n1))
    n1 = _gru(p, "16", n1, inp[1], _up(_pool(n0), *s1), _up(n2, *s1))
    n0 = _gru(p, "08", n0, inp[0], flow, _up(n1, *s0))
    return [n0, n1, n2], flow + _flow_head(p, n0).astype(mx.float32)


class Engine:
    """The MLX network of one loaded model: converted weights, the position table and the forward."""

    def __init__(self, p32: dict[str, mx.array], dtype: str) -> None:
        """Cast the arrays of `prepare` (`p32`, emptied) to the run dtype (`fp32` ones stay float32)."""
        self.dtype = getattr(mx, dtype)
        host = {k: np.array(p32.pop(k)) for k in HOST}
        self.cls, self.grid, self.bias = host["pos.cls"], host["pos.grid"], host["patch.bias"]
        self.p = {k: v if fp32(k) else v.astype(self.dtype) for k, v in p32.items()}
        p32.clear()
        mx.eval(self.p)
        self.vit = Stepped(self.p, depth_of(self.p), HEADS, EPS)
        self.tables: OrderedDict[tuple[int, int], mx.array] = OrderedDict()

    def table(self, h0: int, w0: int) -> mx.array:
        """`[1 + h0 w0, C]` in the run dtype: row 0 = cls token + its position, the rest = positions + patch bias."""
        key = (h0, w0)
        if key not in self.tables:
            table = mx.array(dinov2_table(self.cls, self.grid, self.bias, h0, w0)).astype(self.dtype)
            mx.eval(table)
            self.tables[key] = table
            while len(self.tables) > TABLES:
                self.tables.popitem(last=False)
        self.tables.move_to_end(key)
        return self.tables[key]

    def tokens(self, x: mx.array) -> mx.array:
        """Normalised `[B, 3, H, W]` -> the final-normed tokens `[B, 5 + h0 w0, 1024]` (blocks one in flight)."""
        h0, w0 = x.shape[2] // PATCH, x.shape[3] // PATCH
        table = self.table(h0, w0)
        t = patches(x.astype(self.dtype), PATCH) @ self.p["patch.weight"] + table[1:]
        prefix = mx.concatenate([table[:1], self.p["registers"]])
        t = mx.concatenate([mx.broadcast_to(prefix, (x.shape[0], *prefix.shape)), t], axis=1)
        t, _ = self.vit(t)
        return tap("encoder.norm", auto_layer_norm(t, self.p["norm.weight"], self.p["norm.bias"], EPS))

    def decode(self, tokens: mx.array, h0: int, w0: int) -> mx.array:
        """Tokens -> the maps `[B, 4 * 3.5 h0, ., 5]` float32 (depth, confidence, normal xyz)."""
        p = self.p
        x, x2, x1, x0 = _encoder_features(p, tokens, h0, w0)
        ref = tap("decoder.decoder_mono", _decode_features(p, x, x2, x1, x0.shape[1:3]))
        flow = _start(p, ref)
        mx.eval(ref, flow, x0, x1, x2)
        # upstream's in-place ReLU in `way_branch` rectifies x1 and x2 before the context encoder reads them
        feats = {"04": x0, "08": mx.maximum(x1, 0), "16": mx.maximum(x2, 0)}
        net, inp = [], []
        for i, lvl in enumerate(("04", "08", "16")):
            hidden, context = _context(p, lvl, feats[lvl])
            zqr = tap(f"decoder.context_zqr_convs.{i}", _conv(p, f"zqr{i}", mx.maximum(context, 0)))
            z, r, q = mx.split(zqr, 3, axis=-1)
            net.append(mx.tanh(hidden))
            inp.append((mx.concatenate([z, r], axis=-1), q))
        mx.eval(net, inp)
        for _ in range(ITERS):
            net, flow = _update(p, net, inp, flow)
            mx.async_eval(net, flow)
        mask = _mat(p, "mask.c2", mx.maximum(_conv(p, "mask.c1", net[0]), 0))
        up = _convex(flow, mask)
        depth = mx.clip(up[..., :1] * SCALE + HI, LO, HI)
        normal = _normalise(up[..., 2:])[..., :3]
        return mx.concatenate([depth, up[..., 1:2], normal], axis=-1)

    def __call__(self, x: mx.array) -> mx.array:
        """Normalised `[B, 3, 616, 1064]` -> the maps `[B, 616, 1064, 5]` float32 (lazy)."""
        return self.decode(self.tokens(x), x.shape[2] // PATCH, x.shape[3] // PATCH)


def network_input(
    image: mx.array, size: tuple[int, int], pad: tuple[int, int, int, int], mean: mx.array, std: mx.array
) -> mx.array:
    """`[B, 3, H, W]` in `[0, 1]` -> normalised, resized to `size` (bilinear, half-pixel) and zero-padded NCHW."""
    x = (image - mean) / std
    h, w = x.shape[2:]
    if (h, w) != size:
        x = bilinear(x, size, (h / size[0], w / size[1]), align=False)
    return mx.pad(x, [(0, 0), (0, 0), (pad[0], pad[1]), (pad[2], pad[3])])


def restore(maps: mx.array, size: tuple[int, int], pad: tuple[int, int, int, int]) -> mx.array:
    """Network maps `[B, 616, 1064, C]`: the padding cropped, bilinear (half-pixel) to `size`: `[B, H, W, C]`."""
    m = maps[:, pad[0] : maps.shape[1] - pad[1], pad[2] : maps.shape[2] - pad[3]]
    h, w = m.shape[1:3]
    return bilinear_nhwc(m, size, (h / size[0], w / size[1]), align=False)


__all__ = ["LAYOUT", "Engine", "fp32", "network_input", "prepare", "restore"]
