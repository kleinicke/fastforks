"""OMNI-DC on Apple MLX (`device="mlx"`), channels-last: every stage of `net.py` hand-written, the CG solve included.

The maths of `model.Portable` for a padded, ImageNet-normalised `[B, H, W, 3]` image and the padded sparse depth
`[B, H, W]` (metres, 0 = missing; both sides multiples of 16, at least 32):

- *Monocular depth.* The image is resized (bicubic, `align_corners`, torch's taps as dense matrices) to Depth
  Anything V2's size, `fastforks.shared.depth_anything_v2.mlx_net` runs the ViT-L and the DPT head, the map is
  resized back (bilinear, `align_corners`) and mapped to [0, 1] by its 2 % / 98 % quantiles (one sort).
- *Backbone.* The RGB-D convolutions, two ResNet blocks, the four PVT stages (spatial-reduction attention through
  `fastforks._core.mlx.attention`, a CBAM branch per block), the transposed-conv decoder (each transposed
  convolution as a 2 x 2 convolution to four phases and a depth-to-space) and the four heads. BatchNorms are folded
  at conversion (float64), the two stem convolutions are one (5 -> 64 channels). The position tables are
  interpolated on the host per size.
- *Update block.* The depth encoder of the all-zero input is spatially constant but for a two-pixel frame (a 5 x 5 map
  at conversion, gathered per size); the GRU's z / r gates are one convolution.
- *Solve.* The normal equations and the conjugate gradients in the block domain: the three-scale finite differences
  are 4 x 4 / 2 x 2 / 1 x 1 block sums of the iterate, a five-point Neumann Laplacian on each and a replication
  back (`normal`), the step compiled.
- *Post.* Convex upsampling, `exp`, and the six DySPN steps, one Metal kernel each (softmax of the five affinities,
  five bilinear samples).

Float16 keeps the groups of `GROUP_FP32` in float32: `tests/test_omni_dc_mlx.py::test_float16_islands_are_needed`
shows that the output is NaN without any one of them (and without all). No other group helps (adding one changes the
error to float32 by at most 4e-4 of 8e-4), nor does Depth Anything V2's float32 head convolution. The solve cannot run
in float16 either (NaN); it, the upsampling and the propagation are float32 (they are small: a quarter-resolution map
and one 96-channel map). The solve is also faster here than the PyTorch CPU one it replaces (10 x at 994 x 1482).
"""

from __future__ import annotations

import functools
import math
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import attention, metal_kernel, mx, tuning
from fastforks._core.np_checkpoint import f64
from fastforks._core.preprocess import IMAGENET_MEAN, IMAGENET_STD
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.depth_anything_v2 import mlx_net as dav2

if TYPE_CHECKING:
    from collections.abc import Callable


__all__ = ["LAYOUT", "Engine", "fp32", "host_inputs", "prepare", "sparse_inputs"]

LAYOUT = "omni-dc-v1"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
TABLES = 4  # per-size tables kept (least recently used dropped)

RES = 3  # upstream num_resolution
DOWN = 4  # upstream backbone_output_downsample_rate
MULTIPLE = 16
HIDDEN = 64
PROP, NUM = 6, 5
OFFSETS = ((0, -1), (-1, 0), (0, 0), (1, 0), (0, 1))  # DySPN offsets (x, y)
LAMDA = 5.0
CLAMP = 1.0
GRAD_W = 1 / RES
RTOL = 1e-5
MAXITER = 5000
STALL_TOL, STALL_STEPS = 1e-2, 10
INVALID = 1e5
DAV2_SIZE = 518
QUANT = (0.02, 0.98)
BN_EPS = 1e-5
EDGE = 2  # the depth encoder's constant map: two border pixels on each side

DIMS = (64, 128, 320, 512)
HEADS = (1, 2, 5, 8)
MLP = (8, 8, 4, 4)
SR = (8, 4, 2, 1)
DEPTHS = (3, 4, 6, 3)
GRIDS = (112, 28, 14, 7)  # the position tables' grids
HEAD_DIM = 64
DECODERS = {6: (512, 256, 16), 5: (576, 128, 8), 4: (256, 64, 4), 3: (128, 64, 4), 2: (192, 64, 4)}

_HOST = ("ub.enc", *(f"bb.pvt{i}.pos" for i in range(1, 5)))  # float32 host arrays
_MINE = ("bb.", "ub.", "pr.")  # prefixes of this network's parameters (the rest are Depth Anything V2's)

# Groups that stay float32 in a float16 run (`test_float16_islands_are_needed` in `tests/test_omni_dc_mlx.py`). The
# groups: `lo` (stem, ResNet blocks), `pvt1`..`pvt4`, `dec2`..`dec6`, `hd` (heads), `ub` (update block), `pr` (DySPN
# offsets).
GROUP_FP32: frozenset[str] = frozenset({"pvt2", "pvt3", "pvt4", "dec6", "dec5"})


def group(k: str) -> str:
    """The dtype group of a parameter name ('' for Depth Anything V2's)."""
    if k.startswith("bb."):
        return k.split(".")[1]
    return k.partition(".")[0] if k.startswith(_MINE) else ""


def fp32(k: str) -> bool:
    """Parameters the conversion cache stores float32 whatever the run dtype."""
    if k in _HOST:
        return True
    g = group(k)
    return g in GROUP_FP32 if g else dav2.fp32(k)


# ------------------------------------------------------------------------------------------------ host side
@functools.lru_cache(maxsize=64)
def nearest_index(n: int, m: int) -> np.ndarray:
    """The source indices `F.interpolate(mode="nearest")` reads for `m` of `n` samples (torch's float32 rule)."""
    if n == m:
        return np.arange(m)
    scale = np.float32(n) / np.float32(m)
    return np.minimum(np.floor(np.arange(m, dtype=np.float32) * scale).astype(np.int64), n - 1)


def padded(n: int) -> int:
    """The padded side: a multiple of 16, at least 32."""
    return max(32, (n + MULTIPLE - 1) // MULTIPLE * MULTIPLE)


def host_inputs(image: np.ndarray, prompt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Image `[B, 3, h, w]` in [0, 1], depth `[B, 1, hp, wp]` -> normalised image `[B, H, W, 3]` and depth `[B, H, W]`.

    As `model.prepare`: the depth nearest-resized to the image, missing (<= 0, NaN, inf) = 0, both padded below and
    on the right (the image with the ImageNet mean: 0 once normalised).
    """
    b, _, h, w = image.shape
    d = np.asarray(prompt, dtype=np.float32)[:, 0]
    if d.shape[-2:] != (h, w):
        d = d[:, nearest_index(d.shape[1], h)][:, :, nearest_index(d.shape[2], w)]
    with np.errstate(invalid="ignore"):
        d = np.where(np.isfinite(d) & (d > 0), d, np.float32(0))
    big_h, big_w = padded(h), padded(w)
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    x = np.zeros((b, big_h, big_w, 3), np.float32)
    x[:, :h, :w] = (np.asarray(image, dtype=np.float32).transpose(0, 2, 3, 1) - mean) / std
    dep = np.zeros((b, big_h, big_w), np.float32)
    dep[:, :h, :w] = d
    return x, dep


def sparse_inputs(dep: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sparse depth `[B, H, W]` (0: missing) -> log depth over the median, 1/4 log depth (min-pooled) and 1/4 mask."""
    b, h, w = dep.shape
    valid = dep > 0
    net_in = np.zeros_like(dep)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(b):
            v = dep[i][valid[i]]
            k = (v.size - 1) // 2
            med = np.partition(v, k)[k] if v.size else np.float32(1)
            net_in[i] = np.where(valid[i], np.log(dep[i] / med), np.float32(0))
        small = np.where(valid, dep, np.float32(INVALID)).reshape(b, h // DOWN, DOWN, w // DOWN, DOWN).min((2, 4))
        mask = valid.reshape(b, h // DOWN, DOWN, w // DOWN, DOWN).any((2, 4))
        logsmall = np.where(mask, np.log(small), np.float32(0)).astype(np.float32)
    return net_in, logsmall, mask.astype(np.float32)


def mono_size(h: int, w: int) -> tuple[int, int]:
    """Upstream `resize_image`: the shorter side to 518, both sides rounded (half to even) to a multiple of 14."""
    s = max(DAV2_SIZE / h, DAV2_SIZE / w)
    return round(s * h / 14) * 14, round(s * w / 14) * 14


@functools.lru_cache(maxsize=32)
def bicubic_matrix(n_in: int, n_out: int) -> np.ndarray:
    """`F.interpolate(mode="bicubic", align_corners=True)` of one axis as a dense `[n_out, n_in]` float32 matrix."""
    a = np.float32(-0.75)
    scale = np.float32(n_in - 1) / np.float32(n_out - 1) if n_out > 1 else np.float32(0)
    real = scale * np.arange(n_out, dtype=np.float32)
    i0 = np.floor(real).astype(np.int64)
    t = (real - i0).astype(np.float32)

    def near(x: np.ndarray) -> np.ndarray:  # cubic_convolution1, |x| <= 1
        return ((a + 2) * x - (a + 3)) * x * x + 1

    def far(x: np.ndarray) -> np.ndarray:  # cubic_convolution2, 1 < |x| < 2
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a

    weights = (far(t + 1), near(t), near(1 - t), far(2 - t))
    m = np.zeros((n_out, n_in), np.float32)
    rows = np.arange(n_out)
    for j, wj in enumerate(weights):
        np.add.at(m, (rows, np.clip(i0 - 1 + j, 0, n_in - 1)), wj.astype(np.float32))
    return m


@functools.lru_cache(maxsize=32)
def bilinear_matrix(n_in: int, n_out: int) -> np.ndarray:
    """`F.interpolate(mode="bilinear", align_corners=True)` of one axis as a dense `[n_out, n_in]` float32 matrix."""
    scale = np.float32(n_in - 1) / np.float32(n_out - 1) if n_out > 1 else np.float32(0)
    src = np.arange(n_out, dtype=np.float32) * scale
    i0 = np.minimum(np.floor(src).astype(np.int64), n_in - 1)
    t = (src - i0).astype(np.float32)
    m = np.zeros((n_out, n_in), np.float32)
    rows = np.arange(n_out)
    np.add.at(m, (rows, i0), 1 - t)
    np.add.at(m, (rows, np.minimum(i0 + 1, n_in - 1)), t)
    return m


@functools.lru_cache(maxsize=64)
def _taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear (`align_corners=False`) taps of one axis, torch's (fp32): source indices and weights `[n_out, 2]`."""
    scale = np.float32(n_in) / np.float32(n_out)
    src = np.maximum((np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * scale - np.float32(0.5), np.float32(0))
    i0 = np.minimum(np.floor(src).astype(np.int64), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    t = (src - i0).astype(np.float32)
    first = 1 - t
    one = i0 == i1  # the last sample: both weights on it, the second tap empty
    return np.stack([i0, i1], 1), np.stack([np.where(one, first + t, first), np.where(one, np.float32(0), t)], 1)


def pos_table(grid: np.ndarray, h: int, w: int) -> np.ndarray:
    """A PVT stage's position table `[g * g, C]` for an `h x w` token grid (upstream `PVT._pos`), float32."""
    g = round(grid.shape[0] ** 0.5)
    if h * w == GRIDS[0] ** 2:  # upstream compares every stage with the first one's patch count
        return grid
    t = grid.reshape(g, g, -1)
    # over the two taps only: a dense `[n_out, g]` matrix cost 50 ms at every new size (the same bits for C > 1)
    iy, wy = _taps(g, h)
    t = np.einsum("hj,hjkc->hkc", wy, t[iy])
    ix, wx = _taps(g, w)
    return np.ascontiguousarray(np.einsum("wj,hwjc->hwc", wx, t[:, ix]).reshape(h * w, -1), dtype=np.float32)


def enc_index(n: int) -> np.ndarray:
    """The row (or column) class of the depth encoder's constant map: the two border pixels each side, the rest one."""
    i = np.arange(n)
    return np.where(i < EDGE, i, np.where(i > n - 1 - EDGE, 2 * EDGE - (n - 1 - i), EDGE))


# ------------------------------------------------------------------------------------------------ conversion
def _a(v: np.ndarray) -> mx.array:
    return mx.array(np.ascontiguousarray(v, dtype=np.float32))


def _nhwc(w: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(w.transpose(0, 2, 3, 1))


def _conv_bn(s: dict[str, np.ndarray], conv: str, bn: str, *, transpose: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """A convolution (no bias) with its BatchNorm folded in (float64): the weight (`[I, O, ..]` if transposed), bias."""
    sc = s[bn + ".weight"] / np.sqrt(s[bn + ".running_var"] + BN_EPS)
    w = s[conv + ".weight"]
    w = w * (sc[None, :, None, None] if transpose else sc[:, None, None, None])
    return w, s[bn + ".bias"] - s[bn + ".running_mean"] * sc


def _put_conv(out: dict[str, mx.array], k: str, w: np.ndarray, b: np.ndarray | None = None) -> None:
    out[k + ".weight"] = _a(_nhwc(w))
    if b is not None:
        out[k + ".bias"] = _a(b)


def _put_linear(out: dict[str, mx.array], k: str, s: dict[str, np.ndarray], src: str) -> None:
    out[k + ".weight"] = _a(s[src + ".weight"].T)
    out[k + ".bias"] = _a(s[src + ".bias"])


def _put_cbam(out: dict[str, mx.array], k: str, s: dict[str, np.ndarray], src: str) -> None:
    """A `CBAMBlock`: both convolutions with their BatchNorms folded, the channel and spatial attention."""
    for n in (1, 2):
        _put_conv(out, f"{k}.c{n}", *_conv_bn(s, f"{src}.conv{n}", f"{src}.bn{n}"))
    out[k + ".fc1"] = _a(s[src + ".ca.fc.0.weight"][:, :, 0, 0].T)
    out[k + ".fc2"] = _a(s[src + ".ca.fc.2.weight"][:, :, 0, 0].T)
    out[k + ".sa.weight"] = _a(_nhwc(s[src + ".sa.conv1.weight"]))


def _put_resblock(out: dict[str, mx.array], k: str, s: dict[str, np.ndarray], src: str) -> None:
    for n in (1, 2):
        _put_conv(out, f"{k}.c{n}", *_conv_bn(s, f"{src}.conv{n}", f"{src}.bn{n}"))
    if src + ".downsample.0.weight" in s:
        w, b = _conv_bn(s, src + ".downsample.0", src + ".downsample.1")
        out[k + ".ds.weight"] = _a(w[:, :, 0, 0].T)
        out[k + ".ds.bias"] = _a(b)


# ConvTranspose(3, stride 2, padding 1, output padding 1) as a 2 x 2 convolution on the input padded by one at the
# bottom and right: output row 2 m + a reads input rows m + dy through kernel row `_KMAP[a][dy]` (None: no tap).
_KMAP = ((1, None), (2, 0))


def _convt_phases(w: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`[I, O, 3, 3]` transposed-conv weight (BN folded) -> the 2 x 2 phase convolution `[4 O, 2, 2, I]`, bias."""
    i, o = w.shape[:2]
    out = np.zeros((2, 2, o, 2, 2, i), np.float64)
    for a in range(2):
        for c in range(2):
            for dy in range(2):
                for dx in range(2):
                    ky, kx = _KMAP[a][dy], _KMAP[c][dx]
                    if ky is not None and kx is not None:
                        out[a, c, :, dy, dx, :] = w[:, :, ky, kx].T
    return out.reshape(4 * o, 2, 2, i), np.tile(b, 4)


def _conv_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: int) -> np.ndarray:
    """Zero-padded stride-1 convolution of `[H, W, I]` with `[O, I, kh, kw]` (float64)."""
    h, wd, _ = x.shape
    kh, kw = w.shape[2:]
    xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))
    out = np.zeros((h, wd, w.shape[0])) + b
    for dy in range(kh):
        for dx in range(kw):
            out += xp[dy : dy + h, dx : dx + wd] @ w[:, :, dy, dx].T
    return out


def _encoder_constant(s: dict[str, np.ndarray]) -> np.ndarray:
    """The depth encoder's output for all-zero depth and gradients on a 5 x 5 map `[5, 5, 64]` (float64)."""
    e = "update_block.encoder."

    def cv(x: np.ndarray, n: str, pad: int) -> np.ndarray:
        return _conv_np(x, s[e + n + ".weight"], s[e + n + ".bias"], pad)

    def relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(x, 0)

    dep = relu(cv(relu(cv(np.zeros((5, 5, 1)), "convd1", 3)), "convd2", 1))
    gra = relu(cv(relu(cv(np.zeros((5, 5, 2)), "convg1", 3)), "convg2", 1))
    return np.concatenate([relu(cv(np.concatenate([dep, gra], -1), "conv", 1)), np.zeros((5, 5, 3))], -1)


def _spn_weights(ow: np.ndarray, ob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The offset / affinity convolution's 90 channels as six steps of 16: its ten offsets, five affinities, a zero.

    The checkpoint's channels: offsets `p * 10 + n * 2 + j`, affinities `60 + p * 5 + n`.
    """
    w16 = np.zeros((PROP * 16, *ow.shape[1:]))
    b16 = np.zeros(PROP * 16)
    for p in range(PROP):
        w16[p * 16 : p * 16 + 10], b16[p * 16 : p * 16 + 10] = ow[p * 10 : p * 10 + 10], ob[p * 10 : p * 10 + 10]
        a = 2 * NUM * PROP + p * NUM
        w16[p * 16 + 10 : p * 16 + 15], b16[p * 16 + 10 : p * 16 + 15] = ow[a : a + NUM], ob[a : a + NUM]
    return w16, b16


def prepare(state: dict[str, Any]) -> dict[str, mx.array]:  # noqa: C901, PLR0915 - the layers in sequence
    """Checkpoint tensors (upstream names, `OmniDCNet.checkpoint_keys`) -> the float32 arrays `Engine` uses."""
    dav = {k.removeprefix("depth_module."): state.pop(k) for k in list(state) if k.startswith("depth_module.")}
    out = dav2.prepare(dav)
    keep = ("backbone.", "update_block.", "prop_layer.")
    s = {k: f64(v) for k, v in state.items() if k.startswith(keep)}
    state.clear()
    b = "backbone."

    # stem: conv1_rgb (3 -> 48) and conv1_dep (2 -> 16) on [rgb, net_in, dav2] are one 5 -> 64 convolution
    w = np.zeros((64, 5, 3, 3))
    w[:48, :3] = s[b + "conv1_rgb.0.weight"]
    w[48:, 3:] = s[b + "conv1_dep.0.weight"]
    _put_conv(out, "bb.lo.stem", w, np.concatenate([s[b + "conv1_rgb.0.bias"], s[b + "conv1_dep.0.bias"]]))
    _put_conv(out, "bb.lo.c1", s[b + "conv1.0.weight"], s[b + "conv1.0.bias"])
    for e, n in ((1, 3), (2, 4)):
        for j in range(n):
            _put_resblock(out, f"bb.lo.e{e}.{j}", s, f"{b}former.embed_layer{e}.{j}")

    # PVT
    for i in range(4):
        k, src = f"bb.pvt{i + 1}", f"{b}former."
        _put_conv(out, k + ".pe", s[f"{src}patch_embed{i + 1}.proj.weight"], s[f"{src}patch_embed{i + 1}.proj.bias"])
        out[k + ".pn.weight"] = _a(s[f"{src}patch_embed{i + 1}.norm.weight"])
        out[k + ".pn.bias"] = _a(s[f"{src}patch_embed{i + 1}.norm.bias"])
        pos = s[f"{src}pos_embed{i + 1}"][0]
        out[k + ".pos"] = _a(pos[1:] if i == 3 else pos)  # noqa: PLR2004 - the last stage's class position is dropped
        for j in range(DEPTHS[i]):
            kb, sb = f"{k}.b{j}", f"{src}block{i + 1}.{j}."
            for n in ("norm1", "norm2"):
                out[f"{kb}.{n}.weight"] = _a(s[sb + n + ".weight"])
                out[f"{kb}.{n}.bias"] = _a(s[sb + n + ".bias"])
            for n in ("q", "kv", "proj"):
                _put_linear(out, f"{kb}.{n}", s, sb + "attn." + n)
            if SR[i] > 1:
                _put_conv(out, kb + ".sr", s[sb + "attn.sr.weight"], s[sb + "attn.sr.bias"])
                out[kb + ".srn.weight"] = _a(s[sb + "attn.norm.weight"])
                out[kb + ".srn.bias"] = _a(s[sb + "attn.norm.bias"])
            _put_linear(out, kb + ".fc1", s, sb + "mlp.fc1")
            _put_linear(out, kb + ".fc2", s, sb + "mlp.fc2")
            _put_cbam(out, kb + ".cb", s, sb + "resblock")
            _put_conv(out, kb + ".cat", s[sb + "concat_conv.weight"])

    # decoder
    for n in DECODERS:
        k, src = f"bb.dec{n}", f"{b}dec{n}."
        w, bias = _conv_bn(s, src + "0.0", src + "0.1", transpose=True)
        pw, pb = _convt_phases(w, bias)
        out[k + ".up.weight"] = _a(pw)
        out[k + ".up.bias"] = _a(pb)
        _put_cbam(out, k + ".cb", s, src + "1")

    # heads
    for name, short in (("gd", "gd"), ("cf", "cf"), ("ctx", "ctx"), ("cfi", "cfi")):
        _put_conv(out, f"bb.hd.{short}1", *_conv_bn(s, f"{b}{name}_dec1.0", f"{b}{name}_dec1.1"))
    _put_conv(out, "bb.hd.gd0", s[b + "gd_dec0.0.weight"], s[b + "gd_dec0.0.bias"])
    _put_conv(out, "bb.hd.cf0", s[b + "cf_dec0.weight"], s[b + "cf_dec0.bias"])
    _put_conv(out, "bb.hd.ctx0", s[b + "ctx_dec0.0.weight"], s[b + "ctx_dec0.0.bias"])
    _put_conv(out, "bb.hd.cfi0", s[b + "cfi_dec0.0.weight"], s[b + "cfi_dec0.0.bias"])

    # update block
    u = "update_block."
    out["ub.enc"] = _a(_encoder_constant(s))
    for i in (1, 2):
        zr_w = np.concatenate([s[f"{u}gru.convz{i}.weight"], s[f"{u}gru.convr{i}.weight"]])
        zr_b = np.concatenate([s[f"{u}gru.convz{i}.bias"], s[f"{u}gru.convr{i}.bias"]])
        _put_conv(out, f"ub.zr{i}", zr_w, zr_b)
        _put_conv(out, f"ub.q{i}", s[f"{u}gru.convq{i}.weight"], s[f"{u}gru.convq{i}.bias"])
    for i in range(RES):
        g = f"{u}depth_grad_head.blocks.{i}."
        _put_conv(out, f"ub.g{i}.c1", s[g + "block.0.weight"])
        _put_conv(out, f"ub.g{i}.c2", s[g + "block.2.weight"])
        out[f"ub.g{i}.sk"] = _a(s[g + "skip.0.weight"][:, :, 0, 0].T)
        out[f"ub.d{i}.weight"] = _a(s[f"{u}depth_grad_head.decoders.{i}.weight"][:, :, 0, 0].T)
        out[f"ub.d{i}.bias"] = _a(s[f"{u}depth_grad_head.decoders.{i}.bias"])
    _put_conv(out, "ub.m1", s[u + "mask.0.weight"], s[u + "mask.0.bias"])
    out["ub.m2.weight"] = _a(s[u + "mask.2.weight"][:, :, 0, 0].T)
    out["ub.m2.bias"] = _a(s[u + "mask.2.bias"])

    # DySPN: the 90 offset / affinity channels as six steps of 16
    w16, b16 = _spn_weights(s["prop_layer.conv_offset_aff.weight"], s["prop_layer.conv_offset_aff.bias"])
    _put_conv(out, "pr.oa", w16, b16)
    return out


# ------------------------------------------------------------------------------------------------ network
def _conv(p: dict[str, mx.array], k: str, x: mx.array, pad: int | tuple[int, int] = 1, stride: int = 1) -> mx.array:
    """A convolution (bias if the parameter exists) of `[B, H, W, I]`; the input is cast to the weight's dtype."""
    w = p[k + ".weight"]
    y = mx.conv2d(x.astype(w.dtype), w, stride=stride, padding=pad)
    return y + p[k + ".bias"] if k + ".bias" in p else y


def _relu(x: mx.array) -> mx.array:
    return mx.maximum(x, 0)


def _cbam(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """`CBAMBlock`: conv-conv (BN folded), channel then spatial attention, residual, ReLU."""
    y = _conv(p, k + ".c2", _relu(_conv(p, k + ".c1", x)))
    b = y.shape[0]
    # the spatial mean in float32: a float16 sum over a full-size map overflows to inf
    f = mx.concatenate([y.astype(mx.float32).mean((1, 2)).astype(y.dtype), y.max((1, 2))])  # [2 B, C]
    f = _relu(f @ p[k + ".fc1"]) @ p[k + ".fc2"]
    y = y * mx.sigmoid(f[:b] + f[b:])[:, None, None, :]
    s = mx.concatenate([y.mean(-1, keepdims=True), y.max(-1, keepdims=True)], -1)
    y = y * mx.sigmoid(mx.conv2d(s, p[k + ".sa.weight"], padding=3))
    return _relu(y + x)


def _resblock(p: dict[str, mx.array], k: str, x: mx.array, stride: int = 1) -> mx.array:
    y = _conv(p, k + ".c2", _relu(_conv(p, k + ".c1", x, stride=stride)))
    if k + ".ds.weight" in p:
        x = mx.addmm(p[k + ".ds.bias"], x[:, ::stride, ::stride].astype(y.dtype), p[k + ".ds.weight"])
    return _relu(y + x)


def _layer_norm(p: dict[str, mx.array], k: str, x: mx.array, eps: float) -> mx.array:
    return auto_layer_norm(x, p[k + ".weight"], p[k + ".bias"], eps)


def _linear(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    return mx.addmm(p[k + ".bias"], x, p[k + ".weight"])


def _block(p: dict[str, mx.array], k: str, t: mx.array, h: int, w: int, stage: int) -> mx.array:  # noqa: PLR0913, PLR0917
    """A PVT block: tokens `[B, h * w, C]` -> `[B, h, w, C]` (the block's `concat_conv`)."""
    b, n, c = t.shape
    heads, sr = HEADS[stage], SR[stage]
    n1 = _layer_norm(p, k + ".norm1", t, 1e-6)
    q = _linear(p, k + ".q", n1).reshape(b, n, heads, HEAD_DIM).transpose(0, 2, 1, 3)
    r = n1
    if sr > 1:
        r = _conv(p, k + ".sr", n1.reshape(b, h, w, c), pad=0, stride=sr).reshape(b, -1, c)
        r = _layer_norm(p, k + ".srn", r, BN_EPS)
    kv = _linear(p, k + ".kv", r).reshape(b, r.shape[1], 2, heads, HEAD_DIM)
    o = attention(q, kv[:, :, 0].transpose(0, 2, 1, 3), kv[:, :, 1].transpose(0, 2, 1, 3), scale=HEAD_DIM**-0.5)
    x = t + _linear(p, k + ".proj", o.transpose(0, 2, 1, 3).reshape(b, n, c))
    m = _linear(p, k + ".fc1", _layer_norm(p, k + ".norm2", x, 1e-6))
    x = x + _linear(p, k + ".fc2", m * (1 + mx.erf(m * np.float32(0.7071067811865476))) * 0.5)
    cb = _cbam(p, k + ".cb", t.reshape(b, h, w, c))
    return _conv(p, k + ".cat", mx.concatenate([x.reshape(b, h, w, c), cb.astype(x.dtype)], -1))


def _stage(p: dict[str, mx.array], i: int, x: mx.array, pos: mx.array) -> mx.array:
    """PVT stage `i` (0-based): `[B, H, W, C_in]` -> `[B, H / 2, W / 2, C]`."""
    k = f"bb.pvt{i + 1}"
    y = _conv(p, k + ".pe", x, pad=0, stride=2)
    b, h, w, c = y.shape
    t = _layer_norm(p, k + ".pn", y.reshape(b, h * w, c), BN_EPS) + pos
    for j in range(DEPTHS[i]):
        y = _block(p, f"{k}.b{j}", t, h, w, i)
        t = y.reshape(b, h * w, c)
        mx.async_eval(y)
    return y


def _dec(p: dict[str, mx.array], n: int, x: mx.array) -> mx.array:
    """Decoder stage: transposed conv (x2) + BN + ReLU as a 2 x 2 convolution to four phases, then a CBAM block."""
    k = f"bb.dec{n}"
    b, h, w, _ = x.shape
    y = _relu(_conv(p, k + ".up", mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)]), pad=0))
    y = y.reshape(b, h, w, 2, 2, -1).transpose(0, 1, 3, 2, 4, 5).reshape(b, 2 * h, 2 * w, -1)
    return _cbam(p, k + ".cb", y)


_RESIZE_SOURCE = """
    uint H = x_shape[1], W = x_shape[2], C = x_shape[3], OH = dims[0], OW = dims[1];
    uint lanes = C / L, tid = thread_position_in_grid.x, lane = tid % lanes, pix = tid / lanes;
    uint ox = pix % OW, oy = (pix / OW) % OH, n = pix / (OW * OH);
    float sy = OH > 1 ? float(H - 1) / float(OH - 1) : 0.0f, sx = OW > 1 ? float(W - 1) / float(OW - 1) : 0.0f;
    float fy = float(oy) * sy, fx = float(ox) * sx;
    uint y0 = min(uint(fy), H - 1), x0 = min(uint(fx), W - 1), y1 = min(y0 + 1, H - 1), x1 = min(x0 + 1, W - 1);
    float wy = fy - float(y0), wx = fx - float(x0);
    uint c0 = lane * L, base = n * H * W;
    uint a = (base + y0 * W + x0) * C + c0, b = (base + y0 * W + x1) * C + c0;
    uint c = (base + y1 * W + x0) * C + c0, d = (base + y1 * W + x1) * C + c0, o = pix * C + c0;
    for (uint k = 0; k < L; ++k) {
        float top = mix(float(x[a + k]), float(x[b + k]), wx), bottom = mix(float(x[c + k]), float(x[d + k]), wx);
        out[o + k] = T(mix(top, bottom, wy));
    }
"""
_RESIZE = None


def resize(x: mx.array, h: int, w: int) -> mx.array:
    """`F.interpolate(mode="bilinear", align_corners=True)` of `[B, H, W, C]` in one Metal pass.

    Four taps per output value, read in the storage dtype and blended in float32. The gather-and-blend form of the
    shared head makes several full-size temporaries, which is most of this network's call peak in float32.
    """
    global _RESIZE  # noqa: PLW0603 - one kernel object
    n, h0, w0, c = x.shape
    if (h0, w0) == (h, w):
        return x
    if n > 1 and max(h * w, h0 * w0) * c * n >= 2**32:  # the kernel indexes with 32-bit `uint`
        half = n // 2
        return mx.concatenate([resize(x[:half], h, w), resize(x[half:], h, w)])
    if _RESIZE is None:
        _RESIZE = metal_kernel(
            name="omni_dc_resize", input_names=["x", "dims"], output_names=["out"], source=_RESIZE_SOURCE
        )
    lane = math.gcd(c, tuning().warp_lane)
    return _RESIZE(inputs=[x, mx.array([h, w], dtype=mx.uint32)], template=[("T", x.dtype), ("L", lane)],
                   grid=(n * h * w * (c // lane), 1, 1), threadgroup=(tuning().threadgroup, 1, 1),
                   output_shapes=[(n, h, w, c)], output_dtypes=[x.dtype])[0]  # fmt: skip


def _cat(fd: mx.array, fe: mx.array) -> mx.array:
    """The decoder feature resized (bilinear, `align_corners`) to the encoder's, then concatenated."""
    if fd.shape[1:3] != fe.shape[1:3]:
        fd = resize(fd, fe.shape[1], fe.shape[2])
    return mx.concatenate([fd, fe.astype(fd.dtype)], -1)


def backbone(p: dict[str, mx.array], x: mx.array, pos: list[mx.array]) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """`[B, H, W, 5]` (image, log depth, Depth Anything V2 map) -> guide, DySPN and input confidence, GRU context."""
    fe1 = _relu(_conv(p, "bb.lo.c1", _relu(_conv(p, "bb.lo.stem", x))))
    fe2 = fe1
    for j in range(3):
        fe2 = _resblock(p, f"bb.lo.e1.{j}", fe2)
    fe3 = _resblock(p, "bb.lo.e2.0", fe2, stride=2)
    for j in range(1, 4):
        mx.eval(fe3)  # a convolution's workspace lives until its command buffer ends: one block at a time here
        fe3 = _resblock(p, f"bb.lo.e2.{j}", fe3)
    mx.async_eval(fe1, fe2, fe3)
    feats = []
    y = fe3
    for i in range(4):
        y = _stage(p, i, y, pos[i])
        feats.append(y)
    fe4, fe5, fe6, fe7 = feats
    fd5 = _dec(p, 5, _cat(_dec(p, 6, fe7), fe6))
    fd4 = _dec(p, 4, _cat(fd5, fe5))
    fd2 = _dec(p, 2, _cat(_dec(p, 3, _cat(fd4, fe4)), fe3))
    mx.async_eval(fd2, fd4)
    f2 = _cat(fd2, fe2)
    cf = _relu(_conv(p, "bb.hd.cf1", f2))
    gd = _relu(_conv(p, "bb.hd.gd1", f2))
    guide = _conv(p, "bb.hd.gd0", _cat(gd, fe1))
    conf_spn = _conv(p, "bb.hd.cf0", _cat(cf, fe1))
    f4 = _cat(fd4, fe4)
    context = _conv(p, "bb.hd.ctx0", _relu(_conv(p, "bb.hd.ctx1", f4)))
    conf_in = mx.sigmoid(_conv(p, "bb.hd.cfi0", _relu(_conv(p, "bb.hd.cfi1", f4))))
    return guide, conf_spn, context, conf_in


def _maxpool2(x: mx.array) -> mx.array:
    b, h, w, c = x.shape
    return x[:, : h // 2 * 2, : w // 2 * 2].reshape(b, h // 2, 2, w // 2, 2, c).max((2, 4))


def _gru(p: dict[str, mx.array], h: mx.array, x: mx.array) -> mx.array:
    """`SepConvGRU`: a horizontal (1 x 5), then a vertical (5 x 1) update."""
    for i, pad in ((1, (0, 2)), (2, (2, 0))):
        zr = mx.sigmoid(_conv(p, f"ub.zr{i}", mx.concatenate([h, x], -1), pad))
        z, r = zr[..., :HIDDEN], zr[..., HIDDEN:]
        q = mx.tanh(_conv(p, f"ub.q{i}", mx.concatenate([r * h, x], -1), pad))
        h = (1 - z) * h + z * q
    return h


def update(p: dict[str, mx.array], context: mx.array, enc: mx.array) -> tuple[list[mx.array], mx.array]:
    """Context `[B, h, w, 128]` -> the clamped float32 gradients per resolution `[B, h >> i, w >> i, 2]`, mask."""
    dt = p["ub.zr1.weight"].dtype
    context = context.astype(dt)
    net = mx.tanh(context[..., :HIDDEN])
    x = mx.concatenate([_relu(context[..., HIDDEN:]), mx.broadcast_to(enc, (*net.shape[:3], enc.shape[-1]))], -1)
    h = _gru(p, net, x)
    grads = []
    y = h
    for i in range(RES):
        y = _relu(
            _conv(p, f"ub.g{i}.c2", _relu(_conv(p, f"ub.g{i}.c1", y))) + mx.matmul(y.astype(dt), p[f"ub.g{i}.sk"])
        )
        g = mx.addmm(p[f"ub.d{i}.bias"], y, p[f"ub.d{i}.weight"])
        grads.append(mx.clip(g.astype(mx.float32), -CLAMP, CLAMP))
        if i < RES - 1:
            y = _maxpool2(y)
    mask = _linear(p, "ub.m2", _relu(_conv(p, "ub.m1", h)))
    return grads, mask


# ------------------------------------------------------------------------------------------------ solve
def _block_up(t: mx.array, r: int) -> mx.array:
    """Replicate each value of `[B, h, w]` over `r x r`."""
    b, h, w = t.shape
    return mx.broadcast_to(t[:, :, None, :, None], (b, h, r, w, r)).reshape(b, h * r, w * r)


def system(grads: list[mx.array], small: mx.array, mask: mx.array, conf: mx.array) -> tuple[mx.array, mx.array]:
    """The normal equations `(A^T C A + diag(d)) x = b` of `net.system`: `d` and `b`, `[B, h, w]` float32.

    `A^T` of resolution i's gradients `y` (the first column / row of each is no equation): block values
    `y[bx - 1] - y[bx]` (zeros beyond the ends), per axis, divided by `r^2` and replicated over the `r x r` block.
    """
    d = LAMDA * conf * mask
    b = d * small
    for i, g in enumerate(grads):
        r = 2**i
        yu = g[:, :, 1:, 0] * GRAD_W
        yv = g[:, 1:, :, 1] * GRAD_W
        zc, zr = ((0, 0), (0, 0), (1, 0)), ((0, 0), (1, 0), (0, 0))
        t = (
            mx.pad(yu, zc)
            - mx.pad(yu, ((0, 0), (0, 0), (0, 1)))
            + mx.pad(yv, zr)
            - mx.pad(yv, ((0, 0), (0, 1), (0, 0)))
        )
        b = b + _block_up(t / (r * r), r)
    return d, b


def _lap(s: mx.array) -> mx.array:
    """`(L_x + L_y) s`: the five-point Laplacian with replicated (Neumann) borders."""
    e = mx.pad(s, [(0, 0), (1, 1), (1, 1)], mode="edge")
    return 4 * s - e[:, :-2, 1:-1] - e[:, 2:, 1:-1] - e[:, 1:-1, :-2] - e[:, 1:-1, 2:]


def _sums(x: mx.array, r: int) -> mx.array:
    b, h, w = x.shape
    return x.reshape(b, h // r, r, w // r, r).sum((2, 4))


def normal(p: mx.array, d: mx.array) -> mx.array:
    """`(A^T C A + diag(d)) p` of `net.normal_op`, from the block sums of `p` at the three scales."""
    s2 = _sums(p, 2)
    s4 = _sums(s2, 2)
    t2 = _lap(s2) / 48 + _block_up(_lap(s4) / 768, 2)
    return d * p + _lap(p) / 3 + _block_up(t2, 2)


def _cg_step(  # noqa: PLR0913, PLR0917 - the solver's state
    x: mx.array,
    ax: mx.array,
    r: mx.array,
    p: mx.array,
    rr: mx.array,
    rr_old: mx.array,
    last: mx.array,
    stop: mx.array,
    k: mx.array,
    stall: mx.array,
    done: mx.array,
    d: mx.array,
    b: mx.array,
) -> tuple[mx.array, ...]:
    """One CG iteration of `net.CGState.step`."""
    s = (-1, 1, 1)
    k = k + 1
    beta = rr / mx.where(rr_old == 0, 1e-8, rr_old)
    p = mx.where(k == 1, r, r + beta.reshape(s) * p)
    ap = normal(p, d)
    den = (p * ap).sum((1, 2))
    alpha = (rr / mx.where(den == 0, 1e-8, den)).reshape(s)
    x = mx.where(done, x, x + alpha * p)
    r = r - alpha * ap
    ax = ax + alpha * ap
    rr_old = rr
    rr = (r * r).sum((1, 2))
    res = mx.sqrt(((ax - b) ** 2).sum((1, 2)))
    imp = ((last - res) / last).max()
    stall = mx.where(imp < STALL_TOL, stall + 1, 0)
    done = done | ((k > STALL_STEPS) & (stall >= STALL_STEPS)) | (res <= stop).all() | (k >= MAXITER)
    return x, ax, r, p, rr, rr_old, res, stop, k, stall, done


_STEP: Callable[..., tuple[mx.array, ...]] | None = None


def cg_step() -> Callable[..., tuple[mx.array, ...]]:
    """The CG step, compiled where `tuning().compile_steps`."""
    global _STEP  # noqa: PLW0603 - one compiled function
    if _STEP is None:
        _STEP = mx.compile(_cg_step) if tuning().compile_steps else _cg_step
    return _STEP


def solve(d: mx.array, b: mx.array, chunk: int = 32, first: int | None = None) -> mx.array:
    """Conjugate gradients from zero in chunks of `chunk` steps, one host check each: the iterate of `net.solve`."""
    step = cg_step()
    n = b.shape[0]
    last = mx.sqrt((b * b).sum((1, 2)))
    z = mx.zeros_like(b)
    zero = mx.array(0, mx.int32)
    st = (z, z, b, z, (b * b).sum((1, 2)), mx.ones((n,)), last, RTOL * last, zero, zero, mx.zeros((), mx.bool_))
    steps = first or chunk
    while True:
        for _ in range(steps):
            st = step(*st, d, b)
        if bool(st[-1].item()):
            return st[0]
        steps = chunk


# ------------------------------------------------------------------------------------------------ post
def upsample(x: mx.array, mask: mx.array) -> mx.array:
    """Convex 4 x 4 upsampling of `[B, h, w]` by the mask logits `[B, h, w, 144]` (`k * 16 + a * 4 + b`), then `exp`."""
    b, h, w = x.shape
    m = mx.softmax(mask.astype(mx.float32).reshape(b, h, w, 9, DOWN * DOWN), axis=3)
    xp = mx.pad(x, [(0, 0), (1, 1), (1, 1)])
    u = mx.stack([xp[:, ky : ky + h, kx : kx + w] for ky in range(3) for kx in range(3)], axis=-1)
    o = (m * u[..., None]).sum(3).reshape(b, h, w, DOWN, DOWN).transpose(0, 1, 3, 2, 4).reshape(b, DOWN * h, DOWN * w)
    return mx.exp(o)


_SPN_SOURCE = """
    uint x = thread_position_in_grid.x;
    uint y = thread_position_in_grid.y;
    uint b = thread_position_in_grid.z;
    int H = img_shape[1];
    int W = img_shape[2];
    if (x >= (uint)W || y >= (uint)H) return;
    uint pix = (b * H + y) * W + x;
    const device float* o = oa + (size_t)pix * 96 + step[0] * 16;
    const float OX[5] = {0.f, -1.f, 0.f, 1.f, 0.f};
    const float OY[5] = {-1.f, 0.f, 0.f, 0.f, 1.f};
    float top = o[10];
    for (int n = 1; n < 5; n++) top = max(top, o[10 + n]);
    float den = 0.f;
    float a[5];
    for (int n = 0; n < 5; n++) { a[n] = exp(o[10 + n] - top); den += a[n]; }
    float acc = 0.f;
    for (int n = 0; n < 5; n++) {
        float fx = clamp((float)x + OX[n] + o[2 * n + 1], -2.f, (float)W + 1.f);
        float fy = clamp((float)y + OY[n] + o[2 * n], -2.f, (float)H + 1.f);
        int x0 = (int)floor(fx);
        int y0 = (int)floor(fy);
        float tx = fx - (float)x0;
        float ty = fy - (float)y0;
        float v = 0.f;
        for (int j = 0; j < 2; j++) {
            for (int i = 0; i < 2; i++) {
                int xx = x0 + i;
                int yy = y0 + j;
                if (xx >= 0 && xx < W && yy >= 0 && yy < H) {
                    v += img[(b * H + yy) * W + xx] * (i ? tx : 1.f - tx) * (j ? ty : 1.f - ty);
                }
            }
        }
        acc += v * a[n];
    }
    out[pix] = (1.f - c[pix]) * (acc / den) + cs[pix];
"""
_SPN = None


def _spn_kernel() -> Callable[..., list[mx.array]]:
    global _SPN  # noqa: PLW0603 - one kernel object
    if _SPN is None:
        _SPN = metal_kernel(
            name="omni_dc_spn", input_names=["img", "oa", "c", "cs", "step"], output_names=["out"], source=_SPN_SOURCE
        )
    return _SPN


def spn(p: dict[str, mx.array], depth: mx.array, guide: mx.array, dep: mx.array, conf: mx.array) -> mx.array:
    """The six DySPN steps (`net.OmniDCNet.spn`): `depth`, `dep` `[B, H, W]`, `guide` `[.., 30]`, `conf` `[.., 1]`."""
    b, h, w = depth.shape
    oa = _conv(p, "pr.oa", guide).astype(mx.float32)
    c = mx.sigmoid(conf.astype(mx.float32)[..., 0]) * mx.sign(dep)
    cs = c * dep
    kernel = _spn_kernel()
    x = depth
    for i in range(PROP):
        x = kernel(
            inputs=[x, oa, c, cs, mx.array([i], mx.uint32)],
            grid=(w, h, b),
            threadgroup=(32, 8, 1),
            output_shapes=[(b, h, w)],
            output_dtypes=[mx.float32],
        )[0]
    return x


# ------------------------------------------------------------------------------------------------ engine
class Engine:
    """The MLX network of one loaded model: converted weights, the per-size tables and the Depth Anything V2 engine."""

    def __init__(self, p32: dict[str, mx.array], dtype: str) -> None:
        """Split the arrays of `prepare` (as the conversion cache stored them, `p32`, emptied) by dtype."""
        self.dtype = getattr(mx, dtype)
        self.host = {k: np.array(p32.pop(k)) for k in _HOST}
        mine = {k: p32.pop(k) for k in list(p32) if k.startswith(_MINE)}
        self.dav = dav2.Engine(p32, "vitl", dtype, sigmoid=False, up=resize)  # empties `p32`
        self.p = {k: v if fp32(k) else v.astype(self.dtype) for k, v in mine.items()}
        mx.eval(self.p)
        self.sizes: OrderedDict[tuple[int, int], tuple[list[mx.array], mx.array]] = OrderedDict()

    def _tables(self, h: int, w: int) -> tuple[list[mx.array], mx.array]:
        """Of one padded input size: the PVT position tables (in their stage's dtype) and the depth encoder's map."""
        key = (h, w)
        if key not in self.sizes:
            pos = []
            for i in range(4):
                th, tw = h >> (i + 2), w >> (i + 2)
                t = mx.array(pos_table(self.host[f"bb.pvt{i + 1}.pos"], th, tw))
                pos.append(t.astype(self.p[f"bb.pvt{i + 1}.pe.weight"].dtype))
            hh, ww = h // DOWN, w // DOWN
            enc = self.host["ub.enc"][enc_index(hh)][:, enc_index(ww)]
            self.sizes[key] = (pos, mx.array(enc).astype(self.p["ub.zr1.weight"].dtype)[None])
            mx.eval(self.sizes[key])
            while len(self.sizes) > TABLES:
                self.sizes.popitem(last=False)
        self.sizes.move_to_end(key)
        return self.sizes[key]

    def mono(self, x: mx.array) -> mx.array:
        """Normalised image `[B, H, W, 3]` -> Depth Anything V2's map, quantile-normalised, `[B, H, W]`."""
        b, h, w, c = x.shape
        mh, mw = mono_size(h, w)
        y = (mx.array(bicubic_matrix(h, mh)) @ x.reshape(b, h, w * c)).reshape(b, mh, w, c)
        y = (y.transpose(0, 1, 3, 2) @ mx.array(bicubic_matrix(w, mw).T)).transpose(0, 2, 1, 3)  # [B, C, mh, mw]
        d = self.dav(y.astype(self.dtype))
        d = mx.array(bilinear_matrix(mh, h)) @ d @ mx.array(bilinear_matrix(mw, w).T)
        d = mx.maximum(d, 0)
        s = mx.sort(d.reshape(b, -1), axis=-1)
        n = h * w
        vals = []
        for q in QUANT:
            rank = np.float32(q) * np.float32(n - 1)
            lo, hi = int(np.floor(rank)), int(np.ceil(rank))
            wt = float(rank - np.floor(rank))
            a, c2 = s[:, lo], s[:, hi]
            vals.append(a + wt * (c2 - a) if wt < 0.5 else c2 - (c2 - a) * (1 - wt))  # noqa: PLR2004 - torch.lerp
        lo_v, hi_v = (v.reshape(b, 1, 1) for v in vals)
        return (d - lo_v) / (hi_v - lo_v)

    def __call__(self, x: np.ndarray, dep: np.ndarray) -> mx.array:
        """`host_inputs`' outputs -> the metric depth `[B, H, W]` (lazy, padded)."""
        h, w = x.shape[1:3]
        pos, enc = self._tables(h, w)
        xm = mx.array(x)
        dav = self.mono(xm)
        mx.async_eval(dav)
        net_in, small, mask = sparse_inputs(dep)
        inp = mx.concatenate([xm, mx.array(net_in)[..., None], dav[..., None]], -1)
        guide, conf_spn, context, conf_in = backbone(self.p, inp, pos)
        mx.async_eval(guide, conf_spn, context, conf_in)
        grads, mask_logits = update(self.p, context, enc)
        d, rhs = system(grads, mx.array(small), mx.array(mask), conf_in.astype(mx.float32)[..., 0])
        log_depth = solve(d, rhs)
        depth = upsample(log_depth, mask_logits)
        return spn(self.p, depth, guide, mx.array(dep), conf_spn)
