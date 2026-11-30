# ruff: noqa: PLR0913, PLR0917, PLR2004 - upstream argument lists and fixed sizes
"""ReSplat's encoder (`Net.encode`) on Apple MLX, written in `mlx.core` operations: `MlxReSplat(sd, dtype, ...)(...)`.

The maths of `EncoderReSplat.forward` on all views of one scene, built from the state dict (keys without the
checkpoint's `encoder.` prefix); the refinement (`net/mlx_refine.py`) follows it with the Gaussians as arrays:

- the multi-view UniMatch branch (as DepthSplat's, with log-depth candidates and `lowest` = 4 or 8 as the lowest
  feature resolution): the ResNet-like CNN (instance norms in float32), the 6-block transformer on 2 x 2 / 4 x 4 /
  8 x 8 windows (self and cross-view attention, shifted windows on odd blocks, the 2 nearest cameras' tokens as keys
  and values with more than 3 views, `mlx_core.attention`), the window-tiled sine position embedding;
- the monocular DINOv2 ViT (`mlx_vit.Stepped`, the position table resized on the host): 4 intermediate layers (final
  norm), raw at 1/14 of the (capped) input, bilinear at 1/8;
- the plane-sweep cost volume (128 log-spaced candidates, `exp` for the depth): the camera geometry on the host in
  float64, the correlation of each reference pixel with every target pixel as one matmul per chunk of reference rows
  (bilinear sampling is linear in the target features), four taps per candidate (float32 weights, out-of-image taps
  zero), averaged over the neighbours;
- the regressor (conv, GroupNorm, GELU, the cross-view U-Net, conv, 1 x 1 residual conv) and the depth head, the
  softmax over the candidates in float32 and the probability-weighted log depth;
- the depth DPT upsampler (the residual `[V, h, w, 1]` on the bilinearly upsampled log depth, clamped to the range),
  per chunk of views the latent features (monocular, CNN and multi-view maps shuffled or resized to the latent
  resolution, the pixel-unshuffled image, the latent depth and probability), the Gaussian regressor and `proj`;
- the point transformer with multi-view attention over the unprojected latent points (`mlx_refine.PointTransformer`,
  exact kNN), the Gaussian head, and the Gaussians' decode (rays, offsets, SH colour, activations, `gaussians_per_point`
  expansion) in float32.

It returns the depth `[V, h, w]`, the match probability `[V, h', w']` and the five Gaussian arrays (float32), refined
`iters` times by the hand `Refine`. The caller resizes the views to the network size and expresses the cameras in the
frame of the middle view; the host decode of `model.py` maps the Gaussians back.
"""

from __future__ import annotations

import functools
import math
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import mlx as mlx_core
from fastforks._core.mlx import mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_flow as mf
from fastforks.shared.cspnext.mlx_net import stepped, steps
from fastforks.shared.depth_anything_v2 import mlx_sd as sdh
from fastforks.shared.mlx_vit import Stepped, depth_of, dinov2_table, patches

from .net import mlx_refine as refine_net
from .net.mlx_refine import PointTransformer, Refine

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from fastforks.shared.mlx_flow import Conv

__all__ = ["LAYOUT", "SOURCES", "MlxReSplat", "neighbours"]

LAYOUT = "resplat-mlx-1"
SOURCES = (Path(__file__), Path(mf.__file__), Path(sdh.__file__), Path(refine_net.__file__))

PATCH = 14
DINO_EPS = 1e-6
VIT_LAYERS = (3, 6, 9, 12)  # 1-based blocks of the monocular ViT whose (normalised) outputs the upsampler reads
MONO_MAX = 560  # the monocular branch's longest side (`max_mono_vit_input_size`)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics (upstream's `normalize_images`)
CANDIDATES = 128  # depth candidates
NEIGHBOURS = 2  # views matched per view when there are more than 3 (upstream `local_mv_match`)
UNET_HEADS, UNET_HEAD_CH = 4, 32
COST_BYTES = 64 << 20  # correlation rows of one chunk of reference pixels
FRAMES = 2  # views per upsampler / latent-feature chunk
TABLES = 16  # host tables kept (several per size, least recently used dropped)
RAW = 4 + 3 + 1 + 2 + 3 * refine_net.SH  # rotation, scale, opacity, pixel offset, SH per Gaussian
C0 = 0.28209479177387814  # degree-0 SH constant (upstream RGB2SH)
SCALE_BIAS, SCALE_MIN, SCALE_MAX = 4.0, 1e-6, 1.0  # gaussian_adapter exp_scale_bias, clamp_min_scale, max
LOWRES = {(4, 4): 0.5, (2, 4): 1.0, (4, 16): 1.0, (8, 4): 0.25, (8, 16): 0.5}  # (latent, m): depth / rgb scale
SF = {(4, 4): 2, (2, 4): 2, (4, 16): 4, (8, 4): 2, (8, 16): 4}  # (latent, m): Gaussian grid over the latent grid
SH = refine_net.SH


def neighbours(c2w: np.ndarray) -> np.ndarray:
    """The views each view is matched against, `[V, m]`: all others, or its 2 nearest cameras with more than 3 views.

    Upstream: `argsort(dist)[:, :, :3]` (the view itself first) of the camera centres' distances in float32.
    """
    v = c2w.shape[0]
    if v <= NEIGHBOURS + 1:
        return np.array([[j for j in range(v) if j != i] for i in range(v)], dtype=np.int32).reshape(v, v - 1)
    xyz = c2w[:, :3, 3].astype(np.float32)
    dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    order = np.argsort(dist, axis=1, kind="stable")[:, : NEIGHBOURS + 1]
    return order[:, 1:].astype(np.int32)


def attention_splits(width: int) -> int:
    """Windows per side of the transformer (upstream's rule on the width of the 1/lowest map)."""
    return 8 if width > 192 else 4 if width > 96 else 2


# host tables ---------------------------------------------------------------------------------------------------


def _position(hk: int, wk: int) -> np.ndarray:
    """`PositionEmbeddingSine(64)` of an `hk x wk` window tiled over 2 x 2 windows: `[2 hk, 2 wk, 128]` (y, x)."""

    def axis(n: int) -> np.ndarray:
        e = np.arange(1, n + 1, dtype=np.float64)
        return e / (e[-1] + 1e-6) * 2 * math.pi

    dim = 10000.0 ** (2 * (np.arange(64) // 2) / 64)

    def embed(n: int) -> np.ndarray:
        p = axis(n)[:, None] / dim[None]
        out = np.empty_like(p)
        out[:, 0::2], out[:, 1::2] = np.sin(p[:, 0::2]), np.cos(p[:, 1::2])
        return out

    py, px = embed(hk), embed(wk)
    pos = np.concatenate(
        [np.broadcast_to(py[:, None, :], (hk, wk, 64)), np.broadcast_to(px[None, :, :], (hk, wk, 64))], axis=-1
    )
    return np.tile(pos, (2, 2, 1))


def _shift_masks(h: int, w: int, m: int, s: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean keep masks of the shifted windows (`s` per side): self `[1, s^2, L, L]`, cross `[1, s^2, L, L m]`."""
    hk, wk = h // s, w // s
    sh, sw = hk // 2, wk // 2
    region = np.zeros((h, w))
    cnt = 0
    for hs in (slice(0, -hk), slice(-hk, -sh), slice(-sh, None)):
        for ws in (slice(0, -wk), slice(-wk, -sw), slice(-sw, None)):
            region[hs, ws] = cnt
            cnt += 1
    win = region.reshape(s, hk, s, wk).transpose(0, 2, 1, 3).reshape(s * s, hk * wk)
    own = win[:, :, None]
    keep_self = win[:, None, :] == own
    tiled = win[:, np.arange(hk * wk * m) % (hk * wk)]  # `attn_mask.repeat(b, 1, m)`
    keep_cross = tiled[:, None, :] == own
    return keep_self[None], keep_cross[None]


def _geometry(
    k_norm: np.ndarray, c2w: np.ndarray, nbr: np.ndarray, h: int, w: int, lowest: int
) -> tuple[np.ndarray, np.ndarray]:
    """`M = K R K^-1` `[V, m, 3, 3]` and `B = K t` `[V, m, 3]` of each view (reference) to its neighbours (targets).

    `K`: the reference's intrinsics at the 1/lowest map; `R, t`: `inv(E_target) E_reference` (camera-to-world).
    """
    k = k_norm.astype(np.float64).copy()
    k[:, 0] *= w
    k[:, 1] *= h
    k[:, :2] /= lowest
    kinv = np.linalg.inv(k)
    c = c2w.astype(np.float64)
    inv = np.linalg.inv(c)
    v, m = nbr.shape
    mat = np.empty((v, m, 3, 3))
    vec = np.empty((v, m, 3))
    for i in range(v):
        for j, t in enumerate(nbr[i]):
            pose = inv[t] @ c[i]
            mat[i, j] = k[i] @ pose[:3, :3] @ kinv[i]
            vec[i, j] = k[i] @ pose[:3, 3]
    return mat.astype(np.float32), vec.astype(np.float32)


def _pixels(n_h: int, n_w: int) -> np.ndarray:
    """Upstream `sample_image_grid`: pixel centres `[1, h w, 2]` (x, y) in `[0, 1]`, x fastest."""
    ys, xs = ((np.arange(n, dtype=np.float64) + 0.5) / n for n in (n_h, n_w))
    return np.stack(np.meshgrid(xs, ys, indexing="xy"), -1).reshape(1, -1, 2).astype(np.float32)


# layers --------------------------------------------------------------------------------------------------------


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _edge(x: mx.array) -> mx.array:
    """Replicate padding by 1 of NHWC maps (`padding_mode="replicate"`)."""
    return mx.pad(x, [(0, 0), (1, 1), (1, 1), (0, 0)], mode="edge")


def _instance(x: mx.array) -> mx.array:
    """`InstanceNorm2d` (no affine, eps 1e-5) with float32 statistics."""
    f = x.astype(mx.float32)
    m = f.mean(axis=(1, 2), keepdims=True)
    v = mx.var(f, axis=(1, 2), keepdims=True)
    return ((f - m) * mx.rsqrt(v + 1e-5)).astype(x.dtype)


def _gn(x: mx.array, wb: tuple[mx.array, mx.array], groups: int = 8) -> mx.array:
    """`GroupNorm(groups)` (eps 1e-5, affine) of NHWC maps with float32 statistics and affine, cast back."""
    n, h, w, c = x.shape
    f = x.astype(mx.float32).reshape(n, h * w, groups, c // groups)
    m = f.mean(axis=(1, 3), keepdims=True)
    v = mx.var(f, axis=(1, 3), keepdims=True)
    f = ((f - m) * mx.rsqrt(v + 1e-5)).reshape(n, h, w, c)
    return (f * wb[0] + wb[1]).astype(x.dtype)


def _affine(sd: Mapping[str, Any], name: str) -> tuple[mx.array, mx.array]:
    """The (float32) weight and bias of a norm layer."""
    c = int(sd[f"{name}.weight"].shape[0])
    f32 = mx.float32
    return (
        mf.put((c,), f32, lambda: mf.np64(sd[f"{name}.weight"])),
        mf.put((c,), f32, lambda: mf.np64(sd[f"{name}.bias"])),
    )


def _matrix(sd: Mapping[str, Any], names: tuple[str, ...], dt: mx.Dtype) -> mx.array:
    """The bias-free `Linear`s `names` as one `[in, sum(out)]` weight."""
    i = int(sd[f"{names[0]}.weight"].shape[1])
    o = sum(int(sd[f"{n}.weight"].shape[0]) for n in names)
    return mf.put((i, o), dt, lambda: np.concatenate([mf.np64(sd[f"{n}.weight"]) for n in names], axis=0).T)


def _pointwise(sd: Mapping[str, Any], name: str, dt: mx.Dtype) -> tuple[mx.array, mx.array]:
    """A 1 x 1 `Conv1d` (`[out, in, 1]`) as an `[in, out]` weight and its bias."""
    o, i = (int(n) for n in sd[f"{name}.weight"].shape[:2])
    return (
        mf.put((i, o), dt, lambda: mf.np64(sd[f"{name}.weight"])[:, :, 0].T),
        mf.put((o,), dt, lambda: mf.np64(sd[f"{name}.bias"])),
    )


class _Up:
    """`ConvTranspose2d(kernel=stride)` of NHWC maps: one matmul to `[k, k, out]` per pixel and a pixel shuffle."""

    def __init__(self, sd: Mapping[str, Any], name: str, dt: mx.Dtype) -> None:
        """Convert `name`'s `[in, out, k, k]` weight."""
        i, o, k, _ = (int(n) for n in sd[f"{name}.weight"].shape)
        self.k = k
        self.w = mf.put((i, k * k * o), dt, lambda: mf.np64(sd[f"{name}.weight"]).transpose(0, 2, 3, 1).reshape(i, -1))
        self.b = mf.put((k * k * o,), dt, lambda: np.tile(mf.np64(sd[f"{name}.bias"]), k * k))

    def __call__(self, x: mx.array) -> mx.array:
        """`[N, H, W, in]` -> `[N, k H, k W, out]`."""
        n, h, w, _ = x.shape
        k = self.k
        y = mx.addmm(self.b, x.reshape(-1, x.shape[-1]), self.w)
        return y.reshape(n, h, w, k, k, -1).transpose(0, 1, 3, 2, 4, 5).reshape(n, h * k, w * k, -1)


# multi-view feature extractor ----------------------------------------------------------------------------------


class _Block:
    """UniMatch's `ResidualBlock` (instance norms, no affine)."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype, stride: int) -> None:
        """Convert `p.*`."""
        self.c1 = mf.conv(sd, f"{p}.conv1", dt, stride=stride, bias=False)
        self.c2 = mf.conv(sd, f"{p}.conv2", dt, bias=False)
        has = f"{p}.downsample.0.weight" in sd
        self.down = mf.conv(sd, f"{p}.downsample.0", dt, stride=stride, padding=0) if has else None

    def __call__(self, x: mx.array) -> mx.array:
        """`relu(x' + relu(IN(conv2(relu(IN(conv1(x)))))))`, `x' = IN(downsample(x))` if there is a downsample."""
        y = mf.relu(_instance(self.c1(x)))
        y = mf.relu(_instance(self.c2(y)))
        if self.down is not None:
            x = _instance(self.down(x))
        return mf.relu(x + y)


class _Cnn:
    """The backbone: normalised views -> (64 channels at 1/2, 96 at 1/2 or 1/4, 128 at 1/4 or 1/8)."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype, lowest: int) -> None:
        """Convert `p.*`; `lowest` 8 downsamples in `layer2` as well."""
        self.conv1 = mf.conv(sd, f"{p}.conv1", dt, stride=2, padding=3, bias=False)

        def stride(n: int, b: int) -> int:
            return 2 if b == 0 and (n == 3 or (n == 2 and lowest == 8)) else 1

        self.layers = [[_Block(sd, f"{p}.layer{n}.{b}", dt, stride(n, b)) for b in (0, 1)] for n in (1, 2, 3)]
        self.conv2 = mf.conv(sd, f"{p}.conv2", dt)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """The three maps."""
        x = mf.relu(_instance(self.conv1(x)))
        outs = []
        for layer in self.layers:
            for blk in layer:
                x = blk(x)
            outs.append(x)
        return outs[0], outs[1], self.conv2(outs[2])


def _window(x: mx.array, s: int) -> mx.array:
    """`[V, H, W, C]` -> the `s x s` windows as heads: `[V, s^2, L, C]`."""
    v, h, w, c = x.shape
    hk, wk = h // s, w // s
    return x.reshape(v, s, hk, s, wk, c).transpose(0, 1, 3, 2, 4, 5).reshape(v, s * s, hk * wk, c)


def _unwindow(x: mx.array, hk: int, wk: int, s: int) -> mx.array:
    """`[V, s^2, L, C]` -> `[V, H, W, C]`."""
    v, _, _, c = x.shape
    return x.reshape(v, s, s, hk, wk, c).transpose(0, 1, 3, 2, 4, 5).reshape(v, s * hk, s * wk, c)


def _layer(wt: dict[str, mx.array], x: mx.array, nbr: mx.array, masks: tuple[mx.array, ...] | None) -> mx.array:
    """One transformer block on rolled-and-windowed tokens `[V, s^2, L, C]`: the self layer, then cross layer + FFN.

    The neighbours' keys and values come from the block's input tokens `x`, the key of position `p` of neighbour `j`
    at index `p m + j`.
    """
    c = x.shape[-1]
    scale = c**-0.5
    ln = mx.fast.layer_norm
    q, k, v = mx.split(x @ wt["self.qkv"], 3, axis=-1)
    a = mlx_core.attention(q, k, v, scale=scale, mask=None if masks is None else masks[0])
    s = x + ln(a @ wt["self.merge"], wt["self.n1.w"], wt["self.n1.b"], 1e-5)
    q = s @ wt["cross.q"]
    kv = (x @ wt["cross.kv"])[nbr]  # [V, m, s^2, L, 2 C]
    m = kv.shape[1]
    kv = kv.transpose(0, 2, 3, 1, 4).reshape(kv.shape[0], kv.shape[2], kv.shape[3] * m, 2 * c)
    k, v = mx.split(kv, 2, axis=-1)
    a = mlx_core.attention(q, k, v, scale=scale, mask=None if masks is None else masks[1])
    msg = ln(a @ wt["cross.merge"], wt["cross.n1.w"], wt["cross.n1.b"], 1e-5)
    msg = mx.concatenate([s, msg], axis=-1) @ wt["cross.mlp0"]
    msg = ln(mf.gelu(msg) @ wt["cross.mlp2"], wt["cross.n2.w"], wt["cross.n2.b"], 1e-5)
    return s + msg


def _plain(wt: dict[str, mx.array], x: mx.array, nbr: mx.array, *, splits: int) -> mx.array:
    """A block without shift: `[V, H, W, C]` -> `[V, H, W, C]`."""
    hk, wk = x.shape[1] // splits, x.shape[2] // splits
    return _unwindow(_layer(wt, _window(x, splits), nbr, None), hk, wk, splits)


def _shifted(
    wt: dict[str, mx.array], x: mx.array, nbr: mx.array, mask_self: mx.array, mask_cross: mx.array, *, splits: int
) -> mx.array:
    """A shifted-window block (the maps rolled by half a window; every pointwise projection commutes with the roll)."""
    hk, wk = x.shape[1] // splits, x.shape[2] // splits
    sh = (hk // 2, wk // 2)
    x = mx.roll(x, (-sh[0], -sh[1]), axis=(1, 2))
    y = _unwindow(_layer(wt, _window(x, splits), nbr, (mask_self, mask_cross)), hk, wk, splits)
    return mx.roll(y, sh, axis=(1, 2))


class _Transformer:
    """`MultiViewFeatureTransformer`: 6 blocks (self-attention, then cross-view attention + FFN), shifted when odd."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.layers.*`."""
        self.weights: list[dict[str, mx.array]] = []
        i = 0
        while f"{p}.layers.{i}.self_attn.q_proj.weight" in sd:
            s, c = f"{p}.layers.{i}.self_attn", f"{p}.layers.{i}.cross_attn_ffn"
            w = {
                "self.qkv": _matrix(sd, (f"{s}.q_proj", f"{s}.k_proj", f"{s}.v_proj"), dt),
                "self.merge": _matrix(sd, (f"{s}.merge",), dt),
                "cross.q": _matrix(sd, (f"{c}.q_proj",), dt),
                "cross.kv": _matrix(sd, (f"{c}.k_proj", f"{c}.v_proj"), dt),
                "cross.merge": _matrix(sd, (f"{c}.merge",), dt),
                "cross.mlp0": _matrix(sd, (f"{c}.mlp.0",), dt),
                "cross.mlp2": _matrix(sd, (f"{c}.mlp.2",), dt),
            }
            for key, name in (("self.n1", f"{s}.norm1"), ("cross.n1", f"{c}.norm1"), ("cross.n2", f"{c}.norm2")):
                cc = int(sd[f"{name}.weight"].shape[0])
                w[f"{key}.w"] = mf.put((cc,), dt, lambda n=name: mf.np64(sd[f"{n}.weight"]))
                w[f"{key}.b"] = mf.put((cc,), dt, lambda n=name: mf.np64(sd[f"{n}.bias"]))
            self.weights.append(w)
            i += 1
        self._fns: dict[int, tuple[Callable[..., Any], Callable[..., Any]]] = {}

    def _stepped(self, splits: int) -> tuple[Callable[..., Any], Callable[..., Any]]:
        if splits not in self._fns:  # the window count is static: one compiled pair per count
            self._fns[splits] = (
                stepped(functools.partial(_plain, splits=splits)),
                stepped(functools.partial(_shifted, splits=splits)),
            )
        return self._fns[splits]

    def __call__(self, x: mx.array, nbr: mx.array, masks: tuple[mx.array, mx.array], splits: int) -> mx.array:
        """The tokens `[V, H, W, C]` (the position embedding added) through the blocks."""
        plain, shifted = self._stepped(splits)
        for i, w in enumerate(self.weights):
            x = shifted(w, x, nbr, *masks) if i % 2 else plain(w, x, nbr)
        return x


# regressor and U-Net -------------------------------------------------------------------------------------------


class _Res:
    """The U-Net's `ResBlock` (no timestep): GN, SiLU, conv twice, and a 1 x 1 skip when the channels change."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.*`."""
        self.n1, self.n2 = _affine(sd, f"{p}.in_layers.0"), _affine(sd, f"{p}.out_layers.0")
        self.c1, self.c2 = mf.conv(sd, f"{p}.in_layers.2", dt), mf.conv(sd, f"{p}.out_layers.3", dt)
        has = f"{p}.skip_connection.weight" in sd
        self.skip = mf.conv(sd, f"{p}.skip_connection", dt) if has else None

    def __call__(self, x: mx.array) -> mx.array:
        """The block."""
        h = self.c1(_silu(_gn(x, self.n1)))
        h = self.c2(_silu(_gn(h, self.n2)))
        return (x if self.skip is None else self.skip(x)) + h


class _Attn:
    """The U-Net's `AttentionBlock`: 4 heads of 32 channels over all views' tokens, `qkv` as `[head][q|k|v]`."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.*`."""
        self.norm = _affine(sd, f"{p}.norm")
        self.qkv = _pointwise(sd, f"{p}.qkv", dt)
        self.proj = _pointwise(sd, f"{p}.proj_out", dt)

    def __call__(self, x: mx.array) -> mx.array:
        """`x + proj_out(attention(qkv(norm(x))))` over the `V H W` tokens."""
        v, h, w, c = x.shape
        n = v * h * w
        qkv = mx.addmm(self.qkv[1], _gn(x, self.norm).reshape(n, c), self.qkv[0])
        q, k, val = (qkv.reshape(1, n, UNET_HEADS, 3, UNET_HEAD_CH)[:, :, :, i].transpose(0, 2, 1, 3) for i in range(3))
        a = mlx_core.attention(q, k, val, scale=UNET_HEAD_CH**-0.5)
        a = a.transpose(0, 2, 1, 3).reshape(n, c)
        return x + mx.addmm(self.proj[1], a, self.proj[0]).reshape(v, h, w, c)


class _Upsample:
    """Nearest x2, then a 3 x 3 conv."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.conv`."""
        self.conv = mf.conv(sd, f"{p}.conv", dt)

    def __call__(self, x: mx.array) -> mx.array:
        """`[N, H, W, C]` -> `[N, 2 H, 2 W, C]`."""
        return self.conv(mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2))


def _sequence(sd: Mapping[str, Any], p: str, dt: mx.Dtype, parts: int) -> list[Callable[[mx.array], mx.array]]:
    """The layers of one U-Net block `p.<0..parts>`: res blocks, attentions, upsampling convs, downsampling convs."""
    ops: list[Callable[[mx.array], mx.array]] = []
    for j in range(parts):
        q = f"{p}.{j}"
        if f"{q}.in_layers.0.weight" in sd:
            ops.append(_Res(sd, q, dt))
        elif f"{q}.qkv.weight" in sd:
            ops.append(_Attn(sd, q, dt))
        elif f"{q}.conv.weight" in sd:
            ops.append(_Upsample(sd, q, dt))
        elif f"{q}.op.weight" in sd:
            ops.append(mf.conv(sd, f"{q}.op", dt, stride=2, padding=1))
    return ops


class _Unet:
    """`UNetModel(model_channels=128, channel_mult=[1, 1, 1], num_res_blocks=1)` with cross-view attention."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.*`."""
        self.first = mf.conv(sd, f"{p}.input_blocks.0.0", dt)
        self.inputs = [_sequence(sd, f"{p}.input_blocks.{i}", dt, 3) for i in range(1, 6)]
        self.middle = _sequence(sd, f"{p}.middle_block", dt, 3)
        self.outputs = [_sequence(sd, f"{p}.output_blocks.{i}", dt, 3) for i in range(6)]
        self.norm = _affine(sd, f"{p}.out.0")
        self.last = mf.conv(sd, f"{p}.out.2", dt)

    def __call__(self, x: mx.array) -> mx.array:
        """`[V, H, W, C]` -> `[V, H, W, C]`."""
        h = self.first(x)
        hs = [h]
        for ops in self.inputs:
            for op in ops:
                h = op(h)
            hs.append(h)
        for op in self.middle:
            h = op(h)
        for ops in self.outputs:
            h = mx.concatenate([h, hs.pop()], axis=-1)
            for op in ops:
                h = op(h)
        return self.last(_silu(_gn(h, self.norm)))


class _Match:
    """The regressor, its 1 x 1 residual and the depth head: the cost + features -> log depth, probability."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.*`."""
        self.c0 = mf.conv(sd, f"{p}.regressor.0.0", dt)
        self.n0 = _affine(sd, f"{p}.regressor.0.1")
        self.unet = _Unet(sd, f"{p}.regressor.0.3", dt)
        self.c4 = mf.conv(sd, f"{p}.regressor.0.4", dt)
        self.res = mf.conv(sd, f"{p}.regressor_residual.0", dt)
        self.h0 = mf.conv(sd, f"{p}.depth_head.0.0", dt, padding=0)
        self.h2 = mf.conv(sd, f"{p}.depth_head.0.2", dt, padding=0)

    def __call__(self, x: mx.array, cand: mx.array) -> tuple[mx.array, mx.array]:
        """`x` `[V, h, w, C]`, the candidates' log depths `[D]` -> log depth, largest probability (float32)."""
        y = mf.gelu(_gn(self.c0(x), self.n0))
        y = self.c4(self.unet(y)) + self.res(x)
        y = self.h2(_edge(mf.gelu(self.h0(_edge(y)))))
        prob = mx.softmax(y.astype(mx.float32), axis=-1, precise=True)
        depth = (prob * cand).sum(axis=-1, keepdims=True)
        return depth, prob.max(axis=-1, keepdims=True)


# upsampler, latent features and the Gaussians -----------------------------------------------------------------


def _rcu(c1: Conv, c2: Conv, x: mx.array) -> mx.array:
    """Upstream's `ResidualConvUnit` (ReLU not in place): `conv2(relu(conv1(relu(x)))) + x`."""
    return c2(mf.relu(c1(mf.relu(x)))) + x


class _Dpt:
    """`DPTHead(downsample_factor=lowest)` (depth residual) over the 4 monocular maps, the CNN maps and the mv features.

    The log depth joins the concatenation at the 1/lowest map (index 1 for `lowest` 4, index 2 for 8, where the CNN
    maps are one level lower).
    """

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype, lowest: int) -> None:
        """Convert `p.*`."""
        self.lowest = lowest
        self.cat = [mf.conv(sd, f"{p}.concat_projects.{i}", dt) for i in range(3)]
        self.proj = [mf.conv(sd, f"{p}.projects.{i}", dt) for i in range(4)]
        self.up = [_Up(sd, f"{p}.resize_layers.{i}", dt) for i in (0, 1)]
        self.down = mf.conv(sd, f"{p}.resize_layers.3", dt, stride=2, padding=1)
        s = f"{p}.scratch"
        self.rn = [mf.conv(sd, f"{s}.layer{i + 1}_rn", dt, bias=False) for i in range(4)]
        self.units: list[list[tuple[Conv, Conv] | None]] = []
        self.outs = []
        for i in range(4):
            r = f"{s}.refinenet{i + 1}"
            self.units.append(
                [
                    (mf.conv(sd, f"{r}.resConfUnit{u}.conv1", dt), mf.conv(sd, f"{r}.resConfUnit{u}.conv2", dt))
                    if f"{r}.resConfUnit{u}.conv1.weight" in sd
                    else None
                    for u in (1, 2)
                ]
            )
            self.outs.append(mf.conv(sd, f"{r}.out_conv", dt))
        self.o0 = mf.conv(sd, f"{s}.output_conv.0", dt, padding=0)
        self.o2 = mf.conv(sd, f"{s}.output_conv.2", dt, padding=0)
        o, k = (int(n) for n in sd[f"{s}.output_conv.4.weight"].shape[:2])
        self.w3 = mf.put((k, o), dt, lambda: mf.np64(sd[f"{s}.output_conv.4.weight"])[:, :, 0, 0].T)
        self.b3 = mf.put((o,), dt, lambda: mf.np64(sd[f"{s}.output_conv.4.bias"]))

    def _block(self, i: int, x: mx.array | None, skip: mx.array, size: tuple[int, int]) -> mx.array:
        """`refinenet<i + 1>(x, skip, size=size)` (`x` None: the coarsest block, `skip` its only input)."""
        u1, u2 = self.units[i]
        out = skip if x is None or u1 is None else x + _rcu(*u1, skip)
        assert u2 is not None  # noqa: S101 - every block has its second unit
        out = self.outs[i](_rcu(*u2, out))  # the 1 x 1 conv commutes with the resize (its weights sum to 1)
        if (out.shape[1], out.shape[2]) != size:
            out = sdh.bilinear(out, *size, align=True)
        return out

    def __call__(self, mono: list[mx.array], cnn: list[mx.array], mv: mx.array, depth: mx.array) -> mx.array:
        """The log-depth residual `[N, H, W, 1]` (float32) of a chunk of views."""
        l1 = self.up[0](self.proj[0](mono[0]))
        l2 = self.up[1](self.proj[1](mono[1]))
        l3 = self.proj[2](mono[2])
        l4 = self.down(self.proj[3](mono[3]))
        cat = mx.concatenate
        if self.lowest == 4:
            l1 = self.cat[0](cat([cnn[0], cnn[1], l1], axis=-1))
            l2 = self.cat[1](cat([cnn[2], l2, mv, depth], axis=-1))
            l3 = self.cat[2](l3)
        else:
            l1 = self.cat[0](cat([cnn[0], l1], axis=-1))
            l2 = self.cat[1](cat([cnn[1], l2], axis=-1))
            l3 = self.cat[2](cat([cnn[2], l3, mv, depth], axis=-1))
        rn = [self.rn[0](l1), self.rn[1](l2), self.rn[2](l3), self.rn[3](l4)]
        size = [(m.shape[1], m.shape[2]) for m in rn]
        x = self._block(3, None, rn[3], size[2])
        x = self._block(2, x, rn[2], size[1])
        x = self._block(1, x, rn[1], size[0])
        x = self._block(0, x, rn[0], (2 * size[0][0], 2 * size[0][1]))
        x = mf.gelu(self.o2(_edge(mf.gelu(self.o0(_edge(x))))))
        n, h, w, k = x.shape
        return mx.addmm(self.b3, x.reshape(-1, k), self.w3).reshape(n, h, w, -1).astype(mx.float32)


def _nearest(x: mx.array, size: tuple[int, int]) -> mx.array:
    """`F.interpolate(mode="nearest")` of NHWC maps (source index `(i src) // dst`)."""
    for axis, out in ((1, size[0]), (2, size[1])):
        n = x.shape[axis]
        if n != out:
            x = mx.take(x, mx.array((np.arange(out) * n) // out), axis=axis)
    return x


def _area(x: mx.array, r: int) -> mx.array:
    """`F.interpolate(mode="area")` of NHWC maps by the integer factor `1 / r` (block mean)."""
    if r == 1:
        return x
    n, h, w, c = x.shape
    return x.reshape(n, h // r, r, w // r, r, c).mean(axis=(2, 4))


class _Latent:
    """The latent features of a chunk of views, the Gaussian regressor and `proj`: -> the tokens `[N hl wl, C]`."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype, *, latent: int, fixed: bool, lowest: int) -> None:
        """Convert `gaussian_regressor.*` and `proj`."""
        self.dt, self.latent, self.fixed, self.lowest = dt, latent, fixed, lowest
        self.r0 = mf.conv(sd, "gaussian_regressor.0", dt)
        self.r2 = mf.conv(sd, "gaussian_regressor.2", dt)
        self.proj = refine_net._linear(sd, "proj", dt)  # noqa: SLF001 - the same family's helper

    def _features(self, raw: list[mx.array], cnn: list[mx.array], mv: mx.array, size: tuple[int, int]) -> mx.array:
        """`cat(mono, *cnn, mv)` at the latent resolution `size` (upstream `encode`)."""
        shuffle, resize = refine_net._shuffle, sdh.bilinear  # noqa: SLF001
        h, w = size[0] * self.latent, size[1] * self.latent
        mono = [x if x.shape[1:3] == (h // 16, w // 16) else resize(x, h // 16, w // 16, align=True) for x in raw]
        r = 4 if self.fixed else {4: 4, 2: 8, 8: 2}[self.latent]
        mono_f = mx.concatenate([shuffle(x, r) for x in mono], axis=-1)
        if self.fixed and self.latent == 8:
            mono_f = resize(mono_f, mono_f.shape[1] // 2, mono_f.shape[2] // 2, align=True)
        if self.latent == 2:
            if self.lowest == 8:
                cnn = [cnn[0], shuffle(cnn[1], 2), shuffle(cnn[2], 4)]
                mv = shuffle(mv, 4)
            else:
                cnn = [cnn[0], cnn[1], shuffle(cnn[2], 2)]
                mv = shuffle(mv, 2)
        else:
            cnn = [c if c.shape[1:3] == size else resize(c, *size, align=True) for c in cnn]
            if mv.shape[1:3] != size:
                mv = resize(mv, *size, align=True)
        return mx.concatenate([mono_f, *cnn, mv], axis=-1).astype(self.dt)

    def __call__(
        self,
        images: mx.array,
        depth: mx.array,
        prob: mx.array,
        raw: list[mx.array],
        cnn: list[mx.array],
        mv: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """Views' images, depth, probability and the feature maps -> the tokens `[N hl wl, C]` and the latent depth.

        Images `[N, h, w, 3]`, depth `[N, h, w, 1]`, probability `[N, h', w', 1]` (all float32).
        """
        dt, latent = self.dt, self.latent
        n, h, w, _ = images.shape
        hl, wl = h // latent, w // latent
        feat = self._features(raw, cnn, mv, (hl, wl))
        x = images
        if self.fixed:
            if latent == 8:
                x = _area(x, 2)
            x = refine_net._unshuffle(x, 4)  # noqa: SLF001
        else:
            x = refine_net._unshuffle(x, latent)  # noqa: SLF001
        x = x.astype(dt)
        ld = sdh.bilinear(depth, hl, wl, align=True)
        lprob = _nearest(prob, (hl, wl)).astype(dt)
        out = self.r2(mf.gelu(self.r0(mx.concatenate([x, ld.astype(dt), lprob, feat], axis=-1))))
        z = mx.concatenate([out, x, feat, lprob], axis=-1)
        return refine_net._apply(self.proj, z.reshape(n * hl * wl, -1)), ld  # noqa: SLF001


def _rays(xy: mx.array, kinv: mx.array, rot: mx.array) -> mx.array:
    """Upstream `get_world_rays`' z-normalised directions: pixel centres `[V or 1, n, 2]` -> `[V, n, 3]` (float32)."""
    d = mx.concatenate([xy, mx.ones_like(xy[..., :1])], axis=-1) @ kinv.transpose(0, 2, 1)
    d = d / d[..., 2:]
    return d @ rot.transpose(0, 2, 1)


def _expand(t: mx.array, hl: int, wl: int, r: int) -> mx.array:
    """`b (h w) (c x y) -> b (h x w y) c` for `r x r` Gaussians per latent pixel."""
    v = t.shape[0]
    return t.reshape(v, hl, wl, -1, r, r).transpose(0, 1, 4, 2, 5, 3).reshape(v, hl * r * wl * r, -1)


class MlxReSplat:
    """ReSplat from the state dict `sd` in `dtype` (the name); `__call__`: the views of one scene."""

    def __init__(
        self, sd: Mapping[str, Any], dtype: str, *, latent: int, fixed_latent: bool, m: int, same_points: bool,
        lowest: int,
    ) -> None:  # fmt: skip
        """Convert the weights (through the conversion cache, `mlx_port.recorded`)."""
        dt = self.dtype = mf.DTYPES[dtype]
        f32 = mx.float32
        p = "depth_predictor"
        self.latent_size, self.m, self.lowest = latent, m, lowest
        self.cnn = stepped(_Cnn(sd, f"{p}.backbone", dt, lowest))
        self.transformer = _Transformer(sd, f"{p}.transformer", dt)
        self.dino = sdh.vit(sd, f"{p}.pretrained", dt, table=False)
        heads = int(sd[f"{p}.pretrained.cls_token"].shape[-1]) // 64
        self.dino_blocks = Stepped(self.dino, depth_of(self.dino), heads, DINO_EPS)
        self.match = stepped(_Match(sd, p, dt))
        self.depth_up = stepped(_Dpt(sd, f"{p}.upsampler", dt, lowest))
        self.latent = stepped(_Latent(sd, dt, latent=latent, fixed=fixed_latent, lowest=lowest))
        self.pt = PointTransformer(sd, "pt", dt, 16, mv="pt.mv_blocks")
        self.head = [refine_net._linear(sd, f"gaussian_head.{i}", dt) for i in (0, 2)]  # noqa: SLF001
        self._head_compiled = mx.compile(self._head)
        self.refine = Refine(sd, dt, latent=latent, m=m, same_points=same_points)
        self.mean = mx.array(MEAN, f32).reshape(1, 3, 1, 1)
        self.std = mx.array(STD, f32).reshape(1, 3, 1, 1)
        self._tables: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    def _head(self, x: mx.array) -> mx.array:
        """`gaussian_head`: Linear, GELU, Linear, float32."""
        a, b = self.head
        return refine_net._apply(b, refine_net._gelu(refine_net._apply(a, x))).astype(mx.float32)  # noqa: SLF001

    # host tables (cached per size, least recently used dropped) -------------------------------------------------

    def _cached(self, key: tuple[Any, ...], make: Callable[[], Any]) -> Any:  # noqa: ANN401 - arrays or tuples of them
        if (t := self._tables.get(key)) is None:
            t = self._tables[key] = make()
            while len(self._tables) > TABLES:
                self._tables.popitem(last=False)
        else:
            self._tables.move_to_end(key)
        return t

    def _dino_table(self, h0: int, w0: int) -> mx.array:
        """`[1 + h0 w0, C]` in the run dtype: cls + its position, patch bias + position."""

        def make() -> mx.array:
            p = self.dino
            t = dinov2_table(np.array(p["pos.cls"]), np.array(p["pos.grid"]), np.array(p["pos.bias"]), h0, w0)
            return mx.array(t.astype(np.float32)).astype(self.dtype)

        return self._cached(("dino", h0, w0), make)

    def _position(self, hc: int, wc: int) -> mx.array:
        """The window position embedding of the 1/lowest map `[1, hc, wc, 128]` in the run dtype."""
        return self._cached(
            ("pos", hc, wc),
            lambda: mx.array(_position(hc // 2, wc // 2).astype(np.float32)[None]).astype(self.dtype),
        )

    def _masks(self, hc: int, wc: int, m: int, s: int) -> tuple[mx.array, mx.array]:
        """The shifted blocks' keep masks."""
        return self._cached(("mask", hc, wc, m, s), lambda: tuple(mx.array(a) for a in _shift_masks(hc, wc, m, s)))

    def _grid(self, hc: int, wc: int) -> mx.array:
        """Pixel coordinates `(x, y, 1)` of the 1/lowest map, `[hc wc, 3]` float32."""

        def make() -> mx.array:
            y, x = np.divmod(np.arange(hc * wc), wc)
            return mx.array(np.stack([x, y, np.ones_like(x)], axis=1).astype(np.float32))

        return self._cached(("grid", hc, wc), make)

    def _pixels(self, n_h: int, n_w: int) -> mx.array:
        return self._cached(("pixels", n_h, n_w), lambda: mx.array(_pixels(n_h, n_w)))

    # steps -----------------------------------------------------------------------------------------------------

    def _mono(self, xn: mx.array) -> tuple[list[mx.array], list[mx.array]]:
        """The normalised views `[V, H, W, 3]` (float32) -> the 4 raw maps at 1/14 of the input and at 1/8."""
        v, h, w, _ = xn.shape
        if max(h, w) > MONO_MAX:
            long = max(h, w)
            rh, rw = (
                MONO_MAX // PATCH * PATCH if x == long else int(x / long * MONO_MAX) // PATCH * PATCH for x in (h, w)
            )
        else:
            rh, rw = h // PATCH * PATCH, w // PATCH * PATCH
        h14, w14 = rh // PATCH, rw // PATCH
        if (rh, rw) != (h, w):
            xn = sdh.bilinear(xn, rh, rw, align=True)
        table = self._dino_table(h14, w14)
        x = xn.transpose(0, 3, 1, 2).astype(self.dtype)
        t = patches(x, PATCH) @ self.dino["patch.weight"] + table[1:]
        t = mx.concatenate([mx.broadcast_to(table[None, :1], (v, 1, t.shape[-1])), t], axis=1)
        _, hs = self.dino_blocks(t, None, layers=VIT_LAYERS)
        raw = [
            auto_layer_norm(t[:, 1:], self.dino["norm.weight"], self.dino["norm.bias"], DINO_EPS).reshape(
                v, h14, w14, -1
            )
            for t in hs
        ]
        return raw, [sdh.bilinear(a, h // 8, w // 8, align=True) for a in raw]

    def _correlate(
        self,
        ref: mx.array,
        xy1: mx.array,
        tgt: mx.array,
        mat: mx.array,
        vec: mx.array,
        depth: mx.array,
        size: tuple[int, int],
    ) -> mx.array:
        """The cost of reference rows `ref` `[R, C]` at the candidates `depth` `[D]`: `[R, D]` float32.

        `tgt` `[m, H W, C]`: the neighbours' features; `mat` `[m, 3, 3]`, `vec` `[m, 3]`: this view's host geometry.
        """
        h, w = size
        f32 = mx.float32
        corr = mx.matmul(ref[None], tgt.transpose(0, 2, 1))  # [m, R, H W]: the warp is linear in the target features
        a = mx.matmul(xy1[None], mat.transpose(0, 2, 1))  # [m, R, 3]
        x = a[..., 0:1] * depth + vec[:, None, 0:1]
        y = a[..., 1:2] * depth + vec[:, None, 1:2]
        z = mx.maximum(a[..., 2:3] * depth + vec[:, None, 2:3], 1e-3)
        px, py = mx.clip(x / z, -2, w + 1), mx.clip(y / z, -2, h + 1)
        x0, y0 = mx.floor(px), mx.floor(py)
        fx, fy = px - x0, py - y0
        x0, y0 = x0.astype(mx.int32), y0.astype(mx.int32)
        acc = None
        for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            xi, yi = x0 + dx, y0 + dy
            ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            idx = mx.clip(yi, 0, h - 1) * w + mx.clip(xi, 0, w - 1)
            g = mx.take_along_axis(corr, idx, axis=2).astype(f32) * mx.where(ok, wt, 0.0)
            acc = g if acc is None else acc + g
        assert acc is not None  # noqa: S101 - four taps
        return acc.sum(axis=0) * (1.0 / (tgt.shape[0] * math.sqrt(ref.shape[-1])))

    def _cost(self, mv: mx.array, nbr: np.ndarray, mat: np.ndarray, vec: np.ndarray, depth: np.ndarray) -> mx.array:
        """The cost volume of the multi-view features `[V, h, w, C]`: `[V, h, w, D]` float32, row chunks evaluated."""
        v, h, w, c = mv.shape
        hw = h * w
        m = nbr.shape[1]
        flat = mv.reshape(v, hw, c)
        xy1 = self._grid(h, w)
        rows = max(1, min(hw, COST_BYTES // (m * hw * mv.dtype.size)))
        di = mx.array(depth)
        out = []
        for i in range(v):
            tgt = flat[mx.array(nbr[i])]
            mi, vi = mx.array(mat[i]), mx.array(vec[i])
            parts = []
            for r0 in range(0, hw, rows):
                part = self._correlate(flat[i, r0 : r0 + rows], xy1[r0 : r0 + rows], tgt, mi, vi, di, (h, w))
                mx.eval(part)
                parts.append(part)
            out.append(parts[0] if len(parts) == 1 else mx.concatenate(parts))
        return mx.stack(out).reshape(v, h, w, -1)

    def _decode(
        self,
        out: mx.array,
        depth: mx.array,
        ld: mx.array,
        img: mx.array,
        cam: tuple[mx.array, mx.array, mx.array],
    ) -> dict[str, mx.array]:
        """The Gaussian head's output `[V hl wl, RAW m]` -> the Gaussians (upstream `encode`'s tail), float32."""
        m, latent = self.m, self.latent_size
        v, hl, wl, _ = ld.shape
        _, h, w, _ = img.shape
        kinv, rot_c, org = cam
        r = round(m**0.5)
        raw = out.reshape(v, hl * wl, -1)
        rot, scales, opac, offset, sh = mx.split(raw, [4 * m, 7 * m, 8 * m, 10 * m], axis=-1)
        if m > 1:
            rot, scales, opac, offset, sh = (_expand(t, hl, wl, r) for t in (rot, scales, opac, offset, sh))
        if m > 1:
            f = LOWRES[(latent, m)]
            depths = depth if f == 1 else sdh.bilinear(depth, int(h * f), int(w * f), align=True)
            rgb = img if f == 1 else _area(img, round(1 / f))
        else:
            depths, rgb = ld, _area(img, latent)
        sf = SF.get((latent, m), 1)
        gh, gw = hl * sf, wl * sf
        scale = mx.array(np.array([1.0 / gw, 1.0 / gh], np.float32))
        xy = self._pixels(gh, gw) + (mx.sigmoid(offset) - 0.5) * scale
        means = org + _rays(xy, kinv, rot_c) * depths.reshape(v, -1, 1)
        sh = sh.reshape(v, -1, 3, SH)
        dc = sh[..., :1] + ((rgb.reshape(v, -1, 3) - 0.5) / C0)[..., None]
        return {
            "means": means,
            "scales": mx.clip(mx.logaddexp(scales - SCALE_BIAS, 0.0), SCALE_MIN, SCALE_MAX),
            "rotations": rot,
            "opacities": mx.sigmoid(opac[..., 0]),
            "harmonics": mx.concatenate([dc, sh[..., 1:]], axis=-1),
        }

    def _encode(
        self, images: mx.array, k_norm: np.ndarray, c2w: np.ndarray, near: float, far: float
    ) -> tuple[mx.array, mx.array, dict[str, mx.array], mx.array]:
        dt = self.dtype
        v, _, h, w = images.shape
        lo = self.lowest
        hc, wc = h // lo, w // lo
        nbr = neighbours(c2w)
        mat, vec = _geometry(k_norm, c2w, nbr, h, w, lo)
        log_near, log_far = math.log(near), math.log(far)
        cand = (log_near + np.linspace(0.0, 1.0, CANDIDATES) * (log_far - log_near)).astype(np.float32)
        depth = np.exp(cand.astype(np.float64)).astype(np.float32)  # the cost volume warps at the physical depth

        xn = ((images - self.mean) / self.std).transpose(0, 2, 3, 1)  # [V, H, W, 3] float32
        f1, f2, f3 = self.cnn(xn.astype(dt))
        splits = attention_splits(wc)
        masks = self._masks(hc, wc, nbr.shape[1], splits)
        mv = self.transformer(f3 + self._position(hc, wc), mx.array(nbr), masks, splits)
        raw, maps = self._mono(xn)
        reg_mono = maps[-1] if lo == 8 else sdh.bilinear(maps[-1], h // 4, w // 4, align=True)
        cost = self._cost(mv, nbr, mat, vec, depth)
        x = mx.concatenate([cost.astype(dt), f3, mv, reg_mono], axis=-1)
        logd, prob = self.match(x, mx.array(cand))
        del x, cost, reg_mono

        img = images.transpose(0, 2, 3, 1)  # float32
        depths, tokens, lds = [], [], []
        for c0 in range(0, v, FRAMES):
            s = slice(c0, c0 + FRAMES)
            cnn = [f1[s], f2[s], f3[s]]
            res = self.depth_up([m[s] for m in maps], cnn, mv[s], logd[s].astype(dt))
            full = sdh.bilinear(logd[s], h, w, align=True) + res
            d = mx.exp(mx.clip(full, log_near, log_far))
            tok, ld = self.latent(img[s], d, prob[s], [r[s] for r in raw], cnn, mv[s])
            depths.append(d)
            tokens.append(tok)
            lds.append(ld)
        cat = mx.concatenate
        depth_map = cat(depths) if len(depths) > 1 else depths[0]
        tokens_all = cat(tokens) if len(tokens) > 1 else tokens[0]
        ld_all = cat(lds) if len(lds) > 1 else lds[0]
        del f1, f2, f3, raw, maps, depths, tokens, lds

        hl, wl = ld_all.shape[1:3]
        kinv = mx.array(np.linalg.inv(k_norm.astype(np.float64)).astype(np.float32))
        cam = (kinv, mx.array(c2w[:, :3, :3].astype(np.float32)), mx.array(c2w[:, None, :3, 3].astype(np.float32)))
        dirs = _rays(self._pixels(hl, wl), *cam[:2])
        cloud = (cam[2] + dirs * ld_all.reshape(v, -1, 1)).reshape(-1, 3)
        mx.eval(tokens_all, cloud)
        out = tokens_all + self.pt(cloud, tokens_all, (v, hl, wl))
        mx.eval(out)
        del cloud, tokens_all
        raw_out = refine_net._rows(self._head_compiled, out)  # noqa: SLF001
        condition = out.reshape(v, hl, wl, -1)
        g = self._decode(raw_out, depth_map, ld_all, img, cam)
        g["condition"] = condition
        mx.eval(g)
        return depth_map[..., 0], prob[..., 0], g, img

    def _run(
        self, images: mx.array, k_norm: np.ndarray, c2w: np.ndarray, near: float, far: float, iters: int
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        depth, prob, g, img = self._encode(images, k_norm, c2w, near, far)
        if iters:
            g = self.refine(g, img, k_norm, c2w, near, far, iters)
        else:
            del g["condition"]
        return depth, prob, g

    def __call__(
        self, images: mx.array, k_norm: np.ndarray, c2w: np.ndarray, near: float, far: float, iters: int
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        """Views `[V, 3, H, W]` float32 in `[0, 1]` (H, W multiples of the size multiple) and their cameras.

        `k_norm` `[V, 3, 3]` (intrinsics normalised by the image size), `c2w` `[V, 4, 4]` (numpy), `near`, `far`
        (floats), `iters` refinement steps: returns the depth `[V, H, W]`, the match probability `[V, H/lowest,
        W/lowest]` and the Gaussians `means`, `scales`, `rotations`, `opacities`, `harmonics` (`[V, n, ...]`), all
        float32 and evaluated.
        """
        mf.options(half_wino_f32=False)
        depth, prob, g = steps(self._run, images, k_norm, c2w, near, far, iters)
        mx.eval(depth, prob, g)
        return depth, prob, g
