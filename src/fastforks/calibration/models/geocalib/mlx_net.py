"""GeoCalib's perspective-field network on Apple MLX, channels-last.

`net.modules` / `net.geocalib` without the optimiser: the MSCAN-L encoder, the low-level encoder and the two light
Hamburger heads (up, latitude) for an image `[B, 3, h, w]` in `[0, 1]` (sides multiples of 32) -> the up field,
the latitude field and their confidences, float32, in PyTorch's layout (the Levenberg-Marquardt fit runs on the host).

- every `BatchNorm2d` (eval) is folded into the convolution next to it; the BGR flip and the `* 255` of the encoder's
  input into the first convolution; the layer scales into the projections they follow (a block's attention shortcut,
  `norm1(x)`, is the affine map `a * x + c`, so `x + scale * (proj_2(..) + norm1(x))` is `a' * x + proj_2'(..)`);
- depthwise convolutions are the shared Metal kernel (`ops.depthwise`), 1 x 1 convolutions GEMMs with the bias fused;
- both heads share the encoder maps' resized concatenation; the factorisation starts from the fixed bases of the
  PyTorch runner (`Hamburger.bases`: torch's seed-0 draws, drawn once in the conversion) and runs in float32, as does
  the head's last stage (normalisation, tanh / asin, sigmoid).
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks._core.np_checkpoint import f64
from fastforks.kernels.graph_mlx import ops
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_convcore as mg
from fastforks.shared.mlx_seg import resize

LAYOUT = "geocalib-v4"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
DEPTHS = (3, 3, 12, 3)
DIMS = (64, 128, 320, 512)
HEADS = ("up", "latitude")
BAND = 68  # rows of the full-resolution tail per step
HALO = 5  # rows a band reads beyond its own: five 3 x 3 convolutions
STEPS = 7  # `shared.mscan.NMF_STEPS`
RANK = 64  # `net.modules.Hamburger`'s rank
EPS = 1e-6  # `shared.mscan.NMF_EPS`
BN_EPS = 1e-5
LN_EPS = 1e-5


def fp32(k: str) -> bool:
    """Parameters the conversion cache stores float32 whatever the run dtype.

    The stage patch embeds (`embed1`-`embed3`, strided 3 x 3 convolutions) are float32 islands: rounding their
    weights or running them in float16 moves the golden intrinsics out of bound (each of the three was needed).
    """
    return k.startswith(("norm", "embed1", "embed2", "embed3")) or k.endswith(".bases")


def _bn(state: dict[str, np.ndarray], k: str) -> tuple[np.ndarray, np.ndarray]:
    """The affine map `(scale, shift)` of the eval `BatchNorm2d` `k` (float64)."""
    g, b = f64(state.pop(k + ".weight")), f64(state.pop(k + ".bias"))
    m, v = f64(state.pop(k + ".running_mean")), f64(state.pop(k + ".running_var"))
    state.pop(k + ".num_batches_tracked")
    s = g / np.sqrt(v + BN_EPS)
    return s, b - m * s


def _bases(rng: np.random.RandomState) -> np.ndarray:
    """`F.normalize(torch.rand((1, 512, RANK)), dim=1)` of torch's CPU generator: its 24 low bits per 32-bit draw."""
    raw = rng.randint(0, 2**32, size=512 * RANK, dtype=np.uint32)
    r = ((raw & 0xFFFFFF).astype(np.float32) * np.float32(2.0**-24)).reshape(1, 512, RANK)
    return r / np.maximum(np.sqrt((r**2).sum(1, keepdims=True, dtype=np.float32)), np.float32(1e-12))  # [1, D, R]


def prepare(state: dict[str, Any]) -> dict[str, mx.array]:  # noqa: C901, PLR0915 - a line per layer
    """Checkpoint tensors (upstream `GeoCalib` names, emptied) -> the float32 arrays `forward` uses."""
    out: dict[str, mx.array] = {}

    def take(k: str) -> np.ndarray:
        return f64(state.pop(k))

    def put(k: str, v: np.ndarray) -> None:
        out[k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    def conv(to: str, frm: str, *, bias: bool = True, bn: str | None = None, flip: bool = False) -> None:
        """A dense convolution as `[O, kH, kW, I]`; `bn`: the norm after it, folded."""
        w = take(frm + ".weight")
        b = take(frm + ".bias") if bias else np.zeros(w.shape[0])
        if bn is not None:
            s, t = _bn(state, bn)
            w, b = w * s[:, None, None, None], b * s + t
        if flip:  # RGB -> BGR and [0, 1] -> [0, 255]
            w = w[:, ::-1] * 255.0
        put(to + ".weight", w.transpose(0, 2, 3, 1))
        put(to + ".bias", b)

    def matmul(to: str, w: np.ndarray, b: np.ndarray) -> None:
        put(to + ".weight", w.T)
        put(to + ".bias", b)

    def dw(to: str, frm: str) -> None:
        put(to + ".weight", take(frm + ".weight")[:, 0].transpose(1, 2, 0))  # [kh, kw, C]
        put(to + ".bias", take(frm + ".bias"))

    def pw(frm: str) -> tuple[np.ndarray, np.ndarray]:
        return take(frm + ".weight")[:, :, 0, 0], take(frm + ".bias")

    bb = "backbone."
    conv("embed0.0", bb + "patch_embed1.proj.0", bn=bb + "patch_embed1.proj.1", flip=True)
    conv("embed0.1", bb + "patch_embed1.proj.3", bn=bb + "patch_embed1.proj.4")
    for i in range(1, 4):
        conv(f"embed{i}.0", f"{bb}patch_embed{i + 1}.proj", bn=f"{bb}patch_embed{i + 1}.norm")
    for i, depth in enumerate(DEPTHS):
        put(f"norm{i}.weight", take(f"{bb}norm{i + 1}.weight"))
        put(f"norm{i}.bias", take(f"{bb}norm{i + 1}.bias"))
        for j in range(depth):
            f, k = f"{bb}block{i + 1}.{j}.", f"b{i}.{j}."
            ls1, ls2 = take(f + "layer_scale_1"), take(f + "layer_scale_2")
            s1, t1 = _bn(state, f + "norm1")
            s2, t2 = _bn(state, f + "norm2")
            w, b = pw(f + "attn.proj_1")  # proj_1(norm1(x))
            matmul(k + "proj1", w * s1, b + w @ t1)
            sg = f + "attn.spatial_gating_unit."
            dw(k + "conv0", sg + "conv0")
            for n in range(3):
                dw(f"{k}row{n}", f"{sg}conv{n}_1")
                dw(f"{k}col{n}", f"{sg}conv{n}_2")
            matmul(k + "conv3", *pw(sg + "conv3"))
            w, b = pw(f + "attn.proj_2")  # x + ls1 * (proj_2(g) + norm1(x))
            matmul(k + "proj2", w * ls1[:, None], (b + t1) * ls1)
            put(k + "scale1", 1.0 + ls1 * s1)
            w, b = pw(f + "mlp.fc1")  # fc1(norm2(x))
            matmul(k + "fc1", w * s2, b + w @ t2)
            dw(k + "dw", f + "mlp.dwconv.dwconv")
            w, b = pw(f + "mlp.fc2")  # x + ls2 * fc2(..)
            matmul(k + "fc2", w * ls2[:, None], b * ls2)
    conv("ll1", "ll_enc.conv1.conv")
    conv("ll2", "ll_enc.conv2.conv")

    rng = np.random.RandomState(0)  # = `torch.Generator().manual_seed(0)`: the same MT19937 stream
    # the PyTorch runner's order: up head, then latitude head
    for head in HEADS:
        d = f"perspective_decoder.{head}_head.decoder."
        h = head[:3]
        matmul(h + ".squeeze", *pw(d + "squeeze.conv"))
        matmul(h + ".ham_in", *pw(d + "hamburger.ham_in.conv"))
        matmul(h + ".ham_out", *pw(d + "hamburger.ham_out.conv"))
        matmul(h + ".align", *pw(d + "align.conv"))
        conv(h + ".out", d + "out_conv.conv", bias=False)
        for u in (1, 2):
            for c in (1, 2):
                conv(f"{h}.unit{u}.conv{c}", f"{d}ll_fusion.resConfUnit{u}.conv{c}")
        conv(h + ".unc0", d + "linear_pred_uncertainty.0.conv", bias=False)
        matmul(h + ".unc1", *pw(d + "linear_pred_uncertainty.1"))
        matmul(h + ".pred", *pw(f"perspective_decoder.{head}_head.linear_pred_{'up' if h == 'up' else 'latitude'}"))
        put(h + ".bases", _bases(rng))
    return out


@partial(mx.compile, shapeless=True)
def _gelu(x: mx.array) -> mx.array:
    """Exact GELU, float32 inside, fused (no temporaries)."""
    y = x.astype(mx.float32)
    return (0.5 * y * (1 + mx.erf(y * (1 / math.sqrt(2))))).astype(x.dtype)


def _relu(x: mx.array) -> mx.array:
    return mx.maximum(x, 0)


@partial(mx.compile, shapeless=True)
def _bias_relu(y: mx.array, b: mx.array) -> mx.array:
    return mx.maximum(y + b, 0)


@partial(mx.compile, shapeless=True)
def _bias_add(y: mx.array, b: mx.array, r: mx.array) -> mx.array:
    return y + b + r


@partial(mx.compile, shapeless=True)
def _add_relu(a: mx.array, b: mx.array) -> mx.array:
    return mx.maximum(a + b, 0)


def _conv(p: dict[str, mx.array], k: str, x: mx.array, *, stride: int = 1, relu: bool = False) -> mx.array:
    """Dense 3x3 convolution (padding 1) + bias (+ ReLU), the elementwise tail fused."""
    y = mg._conv2d(x, p[k + ".weight"], (stride, stride), (1, 1), (1, 1), 1)  # noqa: SLF001
    return _bias_relu(y, p[k + ".bias"]) if relu else y + p[k + ".bias"]


def _pw(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """1 x 1 convolution (GEMM, bias fused)."""
    return mg.conv1x1(x, p[k + ".weight"], p[k + ".bias"])


def _dw(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """Depthwise convolution, stride 1, same size."""
    w = p[k + ".weight"]
    kh, kw = w.shape[:2]
    return ops.depthwise(x, w, p[k + ".bias"], (1, 1), (kh // 2, kw // 2), (1, 1))


def _block(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """One MSCAN block on `[B, h, w, C]`."""
    y = _gelu(_pw(p, k + "proj1", x))
    a = _dw(p, k + "conv0", y)
    s = a
    for n in range(3):
        s = s + _dw(p, f"{k}col{n}", _dw(p, f"{k}row{n}", a))
    x = x * p[k + "scale1"] + _pw(p, k + "proj2", _pw(p, k + "conv3", s) * y)
    return x + _pw(p, k + "fc2", _gelu(_dw(p, k + "dw", _pw(p, k + "fc1", x))))


def _nmf(x: mx.array, bases: mx.array) -> mx.array:
    """`shared.mscan.nmf` on `[B, N, D]` (>= 0, float32) with the start `bases` `[1, D, R]` -> `[B, N, D]`."""
    xt = x.swapaxes(1, 2)

    def coefficients(coef: mx.array, bases: mx.array) -> mx.array:
        return coef * (x @ bases) / (coef @ (bases.swapaxes(1, 2) @ bases) + EPS)

    coef = mx.softmax(x @ bases, axis=-1)
    for _ in range(STEPS):
        coef = coefficients(coef, bases)
        bases = bases * (xt @ coef) / (bases @ (coef.swapaxes(1, 2) @ coef) + EPS)
        mx.eval(coef, bases)  # small maps only: keeps the lazy graph from holding copies of `x`
    return coefficients(coef, bases) @ bases.swapaxes(1, 2)


def _unit(p: dict[str, mx.array], k: str, x: mx.array, add: mx.array | None = None) -> mx.array:
    """`ResidualConvUnit`: relu(x) + conv2(relu(conv1(relu(x)))).

    Upstream's first ReLU is in place, so the skip connection `+ x` is the rectified input too.
    """
    x = _relu(x) if add is None else _add_relu(x, add)  # `add`: the fusion's `x + unit1(ll)` before the ReLU
    y = mg._conv2d(_conv(p, k + ".conv1", x, relu=True), p[k + ".conv2.weight"], (1, 1), (1, 1), (1, 1), 1)  # noqa: SLF001
    return _bias_add(y, p[k + ".conv2.bias"], x)


def _head(p: dict[str, mx.array], h: str, x: mx.array, ll: mx.array, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    """One light Hamburger head: squeezed encoder maps and low-level features -> (prediction, log confidence)."""
    b, hh, ww, c = x.shape
    y = _relu(_pw(p, h + ".ham_in", x)).astype(mx.float32).reshape(b, hh * ww, c)
    y = _nmf(y, p[h + ".bases"]).reshape(b, hh, ww, c).astype(dtype)
    x = _relu(x + _relu(_pw(p, h + ".ham_out", y)))  # ham_out is a ConvModule: its own ReLU
    f = _relu(_pw(p, h + ".align", x))
    f = resize(f, (hh * 2, ww * 2))
    f = resize(_conv(p, h + ".out", f, relu=True), (hh * 4, ww * 4))
    return _tail(p, h, f, ll)


def _tail(p: dict[str, mx.array], h: str, f: mx.array, ll: mx.array) -> tuple[mx.array, mx.array]:
    """The full-resolution part of a head, in row bands -> (prediction `[B, H, W, C]`, log confidence `[B, H, W, 1]`).

    `unit2(f + unit1(ll))`, the uncertainty 3 x 3 convolution and the 1 x 1 predictions are five 3 x 3 convolutions
    deep, so a band reads `HALO` rows beyond its own (clamped at the image, whose zero padding is the convolutions').
    """
    mx.eval(f)
    height = f.shape[1]
    preds, uncs = [], []
    for r0 in range(0, height, BAND):
        r1 = min(r0 + BAND, height)
        a, b = max(r0 - HALO, 0), min(r1 + HALO, height)
        fb = _unit(p, h + ".unit2", f[:, a:b], _unit(p, h + ".unit1", ll[:, a:b]))
        u = _pw(p, h + ".unc1", _conv(p, h + ".unc0", fb, relu=True))[:, r0 - a : r1 - a]
        pred = _pw(p, h + ".pred", fb)[:, r0 - a : r1 - a]
        mx.eval(pred, u)
        preds.append(pred)
        uncs.append(u)
    return mx.concatenate(preds, axis=1), mx.concatenate(uncs, axis=1)


class Engine:
    """The MLX network of one loaded model: converted weights and the forward."""

    def __init__(self, p32: dict[str, mx.array], dtype: str) -> None:
        """Cast the float32 parameters of `prepare` (`p32`, emptied) to the run dtype."""
        self.dtype = getattr(mx, dtype)
        self.p = {k: v if fp32(k) else v.astype(self.dtype) for k, v in p32.items()}
        p32.clear()
        for part in ("weight", "bias"):  # both heads' squeeze GEMMs as one, `[1024, 2 * 512]`
            self.p[f"squeeze.{part}"] = mx.concatenate(
                [self.p.pop(f"{h}.squeeze.{part}") for h in ("up", "lat")], axis=-1
            )
        mx.eval(self.p)

    def __call__(self, image: mx.array) -> tuple[mx.array, ...]:
        """Image `[B, 3, h, w]` in `[0, 1]` -> lazy up field, up confidence, latitude field, latitude confidence."""
        p, dtype = self.p, self.dtype
        x = image.transpose(0, 2, 3, 1).astype(dtype)
        ll = _conv(p, "ll2", _conv(p, "ll1", x, relu=True), relu=True)
        x = _gelu(_conv(p, "embed0.0", x, stride=2))
        x = _conv(p, "embed0.1", x, stride=2)
        feats = []
        for i, depth in enumerate(DEPTHS):
            if i:
                x = _conv(p, f"embed{i}.0", x.astype(mx.float32), stride=2).astype(dtype)
            for j in range(depth):
                x = _block(p, f"b{i}.{j}.", x)
                if i < len(DEPTHS) - 1:  # the widest maps: one block in flight
                    mx.eval(x)
            x = auto_layer_norm(x.astype(mx.float32), p[f"norm{i}.weight"], p[f"norm{i}.bias"], LN_EPS).astype(dtype)
            feats.append(x)  # the stage's normed map also feeds the next stage
        size = feats[0].shape[1:3]
        cat = mx.concatenate([feats[0]] + [resize(f, size) for f in feats[1:]], axis=-1)
        squeezed = _relu(_pw(p, "squeeze", cat))  # both heads' squeeze convolutions in one GEMM
        del cat
        mx.eval(squeezed, ll)  # the encoder's temporaries go before the heads start
        out = []
        for name, x in zip(("up", "lat"), mx.split(squeezed, 2, axis=-1), strict=True):
            pred, u = _head(p, name, x, ll, dtype)
            pred = pred.astype(mx.float32)
            conf = mx.sigmoid(u.astype(mx.float32))[..., 0]
            if name == "up":  # F.normalize(dim=1)
                pred = pred / mx.maximum(mx.sqrt(mx.sum(mx.square(pred), axis=-1, keepdims=True)), 1e-12)
            else:
                eps = 1e-5
                pred = mx.arcsin(mx.clip(mx.tanh(pred), -1 + eps, 1 - eps))
            out += [pred.transpose(0, 3, 1, 2), conf]
            mx.eval(out)  # one head's full-resolution maps at a time
        return tuple(out)
