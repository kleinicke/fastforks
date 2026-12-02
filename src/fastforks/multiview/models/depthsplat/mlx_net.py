"""DepthSplat on Apple MLX, written in `mlx.core` operations: `MlxDepthSplat(sd, dtype)(images, geometry)`.

The maths of `Net.forward` (`EncoderDepthSplat` up to the Gaussian head) on all views of one scene, built from the
state dict (keys without the checkpoint's `encoder.` prefix):

- the multi-view UniMatch branch: the ResNet-like CNN (instance norms in float32, 1/2 and 1/4 maps), the 6-block
  transformer on 2 x 2 windows (self and cross-view attention, shifted windows on odd blocks with upstream's mask,
  the neighbours' tokens as keys and values, `mlx_core.attention`), the window-tiled sine position embedding;
- the monocular DINOv2 ViT-S (`mlx_vit.Stepped`, LayerScale folded, the position table resized on the host by
  DINOv2's `interpolate_offset` bicubic weights): 4 intermediate layers (final norm) at 1/8, the last one at 1/4;
- the plane-sweep cost volume (128 inverse-depth candidates): the camera geometry on the host in float64
  (`M = K R K^-1`, `B = K t` per view and neighbour); the correlation of each reference pixel with every target
  pixel is one matmul per chunk of reference rows (bilinear sampling is linear in the target features, so the matmul
  commutes with the warp); the four taps of every candidate are gathered from those rows (float32 weights,
  out-of-image taps zero as `grid_sample`'s zero padding), averaged over the neighbours;
- the regressor (3 x 3 conv, GroupNorm, GELU, the cross-view U-Net with attention over all views' tokens, a 3 x 3
  conv, the 1 x 1 residual conv) and the depth head (replicate-padded convs), the softmax over the candidates in
  float32 and the weighted inverse depth;
- the two DPT upsamplers (the depth one with the inverse depth in its 1/4 concatenation, the feature one returning
  the 64-channel full-resolution features), the bilinear depth, the clamp and `1 / inverse depth`, the Gaussian
  regressor and head (replicate-padded) on `[image, depth, match probability, features]`.

It returns the depth `[V, H, W]`, the match probability `[V, H, W]` and the raw Gaussian head output
`[V, H, W, 37]` (float32); the Gaussian parameters' activations and the adapter stay on the host (`model.py`). The
caller resizes the views to the network size (multiples of 16) and scales the scene to near = 1.
"""

from __future__ import annotations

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

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from fastforks.shared.mlx_flow import Conv

__all__ = ["LAYOUT", "SOURCES", "MlxDepthSplat", "neighbours"]

LAYOUT = "depthsplat-mlx-2"
SOURCES = (Path(__file__), Path(mf.__file__), Path(sdh.__file__))

PATCH = 14
VIT_HEADS, DINO_EPS = 6, 1e-6
VIT_LAYERS = (3, 6, 9, 12)  # 1-based blocks of the monocular ViT whose (normalised) outputs the upsamplers read
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics (upstream's `normalize_images`)
CANDIDATES = 128  # depth candidates
NEIGHBOURS = 2  # views matched per view when there are more than 3 (upstream `local_mv_match`)
SPLITS = 2  # attention windows per side
UNET_HEADS, UNET_HEAD_CH = 4, 32
COST_BYTES = 64 << 20  # correlation rows of one chunk of reference pixels
FRAMES = 2  # views per upsampler / Gaussian chunk
TABLES = 16  # host tables kept (several per size, least recently used dropped)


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


# host tables ---------------------------------------------------------------------------------------------------


def _position(hk: int, wk: int) -> np.ndarray:
    """`PositionEmbeddingSine(64)` of an `hk x wk` window tiled over the 2 x 2 windows: `[2 hk, 2 wk, 128]` (y, x)."""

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
    return np.tile(pos, (SPLITS, SPLITS, 1))


def _shift_masks(h: int, w: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean keep masks of the shifted windows: self `[1, 4, L, L]`, cross `[1, 4, L, L m]` (upstream's tiling)."""
    hk, wk = h // SPLITS, w // SPLITS
    sh, sw = hk // 2, wk // 2
    region = np.zeros((h, w))
    cnt = 0
    for hs in (slice(0, -hk), slice(-hk, -sh), slice(-sh, None)):
        for ws in (slice(0, -wk), slice(-wk, -sw), slice(-sw, None)):
            region[hs, ws] = cnt
            cnt += 1
    win = region.reshape(SPLITS, hk, SPLITS, wk).transpose(0, 2, 1, 3).reshape(SPLITS * SPLITS, hk * wk)
    own = win[:, :, None]
    keep_self = win[:, None, :] == own
    tiled = win[:, np.arange(hk * wk * m) % (hk * wk)]  # `attn_mask.repeat(b, 1, m)`
    keep_cross = tiled[:, None, :] == own
    return keep_self[None], keep_cross[None]


def _geometry(k_norm: np.ndarray, c2w: np.ndarray, nbr: np.ndarray, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """`M = K R K^-1` `[V, m, 3, 3]` and `B = K t` `[V, m, 3]` of each view (reference) to its neighbours (targets).

    `K`: the reference's intrinsics at the 1/4 map; `R, t`: `inv(E_target) E_reference` (camera-to-world matrices).
    """
    k = k_norm.astype(np.float64).copy()
    k[:, 0] *= w
    k[:, 1] *= h
    k[:, :2] /= 4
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
    """The backbone: normalised views `[V, H, W, 3]` -> (64 channels at 1/2, 96 at 1/2, 128 at 1/4)."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.*`."""
        self.conv1 = mf.conv(sd, f"{p}.conv1", dt, stride=2, padding=3, bias=False)
        self.layers = [
            [_Block(sd, f"{p}.layer{n}.{b}", dt, 2 if (n, b) == (3, 0) else 1) for b in (0, 1)] for n in (1, 2, 3)
        ]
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


def _window(x: mx.array) -> mx.array:
    """`[V, H, W, C]` -> the 2 x 2 windows as heads: `[V, 4, L, C]`."""
    v, h, w, c = x.shape
    hk, wk = h // SPLITS, w // SPLITS
    return x.reshape(v, SPLITS, hk, SPLITS, wk, c).transpose(0, 1, 3, 2, 4, 5).reshape(v, SPLITS * SPLITS, hk * wk, c)


def _unwindow(x: mx.array, hk: int, wk: int) -> mx.array:
    """`[V, 4, L, C]` -> `[V, H, W, C]`."""
    v, _, _, c = x.shape
    return x.reshape(v, SPLITS, SPLITS, hk, wk, c).transpose(0, 1, 3, 2, 4, 5).reshape(v, SPLITS * hk, SPLITS * wk, c)


def _layer(wt: dict[str, mx.array], x: mx.array, nbr: mx.array, masks: tuple[mx.array, ...] | None) -> mx.array:
    """One transformer block on rolled-and-windowed tokens `[V, 4, L, C]`: the self layer, then the cross layer + FFN.

    The neighbours' keys and values come from the block's input tokens `x` (upstream's `feature0` / `feature1` of the
    layer pair), the key of position `p` of neighbour `j` at index `p m + j`.
    """
    c = x.shape[-1]
    scale = c**-0.5
    ln = mx.fast.layer_norm
    q, k, v = mx.split(x @ wt["self.qkv"], 3, axis=-1)
    a = mlx_core.attention(q, k, v, scale=scale, mask=None if masks is None else masks[0])
    s = x + ln(a @ wt["self.merge"], wt["self.n1.w"], wt["self.n1.b"], 1e-5)
    q = s @ wt["cross.q"]
    kv = (x @ wt["cross.kv"])[nbr]  # [V, m, 4, L, 2 C]
    m = kv.shape[1]
    kv = kv.transpose(0, 2, 3, 1, 4).reshape(kv.shape[0], kv.shape[2], kv.shape[3] * m, 2 * c)
    k, v = mx.split(kv, 2, axis=-1)
    a = mlx_core.attention(q, k, v, scale=scale, mask=None if masks is None else masks[1])
    msg = ln(a @ wt["cross.merge"], wt["cross.n1.w"], wt["cross.n1.b"], 1e-5)
    msg = mx.concatenate([s, msg], axis=-1) @ wt["cross.mlp0"]
    msg = ln(mf.gelu(msg) @ wt["cross.mlp2"], wt["cross.n2.w"], wt["cross.n2.b"], 1e-5)
    return s + msg


def _plain(wt: dict[str, mx.array], x: mx.array, nbr: mx.array) -> mx.array:
    """A block without shift: `[V, H, W, C]` -> `[V, H, W, C]`."""
    hk, wk = x.shape[1] // SPLITS, x.shape[2] // SPLITS
    return _unwindow(_layer(wt, _window(x), nbr, None), hk, wk)


def _shifted(
    wt: dict[str, mx.array], x: mx.array, nbr: mx.array, mask_self: mx.array, mask_cross: mx.array
) -> mx.array:
    """A shifted-window block (the maps rolled by half a window; every pointwise projection commutes with the roll)."""
    hk, wk = x.shape[1] // SPLITS, x.shape[2] // SPLITS
    sh = (hk // 2, wk // 2)
    x = mx.roll(x, (-sh[0], -sh[1]), axis=(1, 2))
    y = _unwindow(_layer(wt, _window(x), nbr, (mask_self, mask_cross)), hk, wk)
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
        self.plain = stepped(_plain)
        self.shifted = stepped(_shifted)

    def __call__(self, x: mx.array, nbr: mx.array, masks: tuple[mx.array, mx.array]) -> mx.array:
        """The tokens `[V, H, W, C]` (the position embedding added) through the blocks."""
        for i, w in enumerate(self.weights):
            x = self.shifted(w, x, nbr, *masks) if i % 2 else self.plain(w, x, nbr)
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
    """The regressor, its 1 x 1 residual and the depth head: the 768-channel input -> inverse depth, probability."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.*`."""
        self.c0 = mf.conv(sd, f"{p}.regressor.0.0", dt)
        self.n0 = _affine(sd, f"{p}.regressor.0.1")
        self.unet = _Unet(sd, f"{p}.regressor.0.3", dt)
        self.c4 = mf.conv(sd, f"{p}.regressor.0.4", dt)
        self.res = mf.conv(sd, f"{p}.regressor_residual.0", dt)
        self.h0 = mf.conv(sd, f"{p}.depth_head.0.0", dt, padding=0)
        self.h2 = mf.conv(sd, f"{p}.depth_head.0.2", dt, padding=0)

    def __call__(self, x: mx.array, inv: mx.array) -> tuple[mx.array, mx.array]:
        """`x` `[V, h, w, 768]`, the candidates' inverse depths `[V, D]` -> inverse depth, largest probability."""
        y = mf.gelu(_gn(self.c0(x), self.n0))
        y = self.c4(self.unet(y)) + self.res(x)
        y = self.h2(_edge(mf.gelu(self.h0(_edge(y)))))
        prob = mx.softmax(y.astype(mx.float32), axis=-1, precise=True)
        depth = (prob * inv[:, None, None, :]).sum(axis=-1, keepdims=True)
        return depth, prob.max(axis=-1, keepdims=True)


# upsamplers and the Gaussian head ------------------------------------------------------------------------------


def _rcu(c1: Conv, c2: Conv, x: mx.array) -> mx.array:
    """Upstream's `ResidualConvUnit` (ReLU not in place): `conv2(relu(conv1(relu(x)))) + x`."""
    return c2(mf.relu(c1(mf.relu(x)))) + x


class _Dpt:
    """`DPTHead` (`downsample_factor=4`, one scale) over the 4 monocular maps, the CNN maps, the multi-view features.

    With `depth`: the inverse depth joins the 1/4 concatenation and the output convs give the residual `[N, H, W, 1]`;
    without: the fused 64-channel full-resolution features.
    """

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype, *, depth: bool) -> None:
        """Convert `p.*`."""
        self.depth = depth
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
        if depth:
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

    def __call__(self, mono: list[mx.array], cnn: list[mx.array], mv: mx.array, inv: mx.array | None) -> mx.array:
        """The fused features (or the depth residual) of a chunk of views."""
        l1 = self.up[0](self.proj[0](mono[0]))
        l2 = self.up[1](self.proj[1](mono[1]))
        l3 = self.proj[2](mono[2])
        l4 = self.down(self.proj[3](mono[3]))
        l1 = self.cat[0](mx.concatenate([cnn[0], cnn[1], l1], axis=-1))
        parts = [cnn[2], l2, mv] + ([inv] if self.depth and inv is not None else [])
        l2 = self.cat[1](mx.concatenate(parts, axis=-1))
        l3 = self.cat[2](l3)
        rn = [self.rn[0](l1), self.rn[1](l2), self.rn[2](l3), self.rn[3](l4)]
        size = [(m.shape[1], m.shape[2]) for m in rn]
        x = self._block(3, None, rn[3], size[2])
        x = self._block(2, x, rn[2], size[1])
        x = self._block(1, x, rn[1], size[0])
        x = self._block(0, x, rn[0], (2 * size[0][0], 2 * size[0][1]))
        if not self.depth:
            return x
        x = mf.gelu(self.o2(_edge(mf.gelu(self.o0(_edge(x))))))
        n, h, w, k = x.shape
        return mx.addmm(self.b3, x.reshape(-1, k), self.w3).reshape(n, h, w, -1).astype(mx.float32)


class _Gaussians:
    """`gaussian_regressor` and `gaussian_head`: `[image, depth, probability, features]` -> the raw 37 channels."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        """Convert the two small conv stacks."""
        self.r0 = mf.conv(sd, "gaussian_regressor.0", dt)
        self.r2 = mf.conv(sd, "gaussian_regressor.2", dt)
        self.h0 = mf.conv(sd, "gaussian_head.0", dt, padding=0)
        self.h2 = mf.conv(sd, "gaussian_head.2", dt, padding=0)

    def __call__(self, img: mx.array, depth: mx.array, prob: mx.array, feat: mx.array) -> mx.array:
        """The raw head output `[N, H, W, 37]`."""
        out = self.r2(mf.gelu(self.r0(mx.concatenate([img, depth, prob, feat], axis=-1))))
        x = mx.concatenate([out, img, feat, prob], axis=-1)
        return self.h2(_edge(mf.gelu(self.h0(_edge(x)))))


class MlxDepthSplat:
    """DepthSplat from the state dict `sd` in `dtype` (the name); `__call__`: the views of one scene."""

    def __init__(self, sd: Mapping[str, Any], dtype: str) -> None:
        """Convert the weights (through the conversion cache, `mlx_port.recorded`)."""
        dt = self.dtype = mf.DTYPES[dtype]
        f32 = mx.float32
        p = "depth_predictor"
        self.cnn = stepped(_Cnn(sd, f"{p}.backbone", dt))
        self.transformer = _Transformer(sd, f"{p}.transformer", dt)
        self.dino = sdh.vit(sd, f"{p}.pretrained", dt, table=False)
        self.dino_blocks = Stepped(self.dino, depth_of(self.dino), VIT_HEADS, DINO_EPS)
        self.match = stepped(_Match(sd, p, dt))
        self.depth_up = stepped(_Dpt(sd, f"{p}.upsampler", dt, depth=True))
        self.feature_up = stepped(_Dpt(sd, "feature_upsampler", dt, depth=False))
        self.gaussians = stepped(_Gaussians(sd, dt))
        self.mean = mx.array(MEAN, f32).reshape(1, 3, 1, 1)
        self.std = mx.array(STD, f32).reshape(1, 3, 1, 1)
        self._tables: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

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

    def _position(self, h4: int, w4: int) -> mx.array:
        """The window position embedding of the 1/4 map `[1, h4, w4, 128]` in the run dtype."""
        return self._cached(
            ("pos", h4, w4),
            lambda: mx.array(_position(h4 // SPLITS, w4 // SPLITS).astype(np.float32)[None]).astype(self.dtype),
        )

    def _masks(self, h4: int, w4: int, m: int) -> tuple[mx.array, mx.array]:
        """The shifted blocks' keep masks."""
        return self._cached(("mask", h4, w4, m), lambda: tuple(mx.array(a) for a in _shift_masks(h4, w4, m)))

    def _grid(self, h4: int, w4: int) -> mx.array:
        """Pixel coordinates `(x, y, 1)` of the 1/4 map, `[h4 w4, 3]` float32."""

        def make() -> mx.array:
            y, x = np.divmod(np.arange(h4 * w4), w4)
            return mx.array(np.stack([x, y, np.ones_like(x)], axis=1).astype(np.float32))

        return self._cached(("grid", h4, w4), make)

    # steps -----------------------------------------------------------------------------------------------------

    def _mono(self, xn: mx.array) -> tuple[list[mx.array], mx.array]:
        """The normalised views `[V, H, W, 3]` (float32) -> the 4 maps at 1/8 and the last one at 1/4 (384 channels)."""
        v, h, w, _ = xn.shape
        h14, w14 = h // PATCH, w // PATCH
        if (h14 * PATCH, w14 * PATCH) != (h, w):
            xn = sdh.bilinear(xn, h14 * PATCH, w14 * PATCH, align=True)
        table = self._dino_table(h14, w14)
        x = xn.transpose(0, 3, 1, 2).astype(self.dtype)
        t = patches(x, PATCH) @ self.dino["patch.weight"] + table[1:]
        t = mx.concatenate([mx.broadcast_to(table[None, :1], (v, 1, t.shape[-1])), t], axis=1)
        _, hs = self.dino_blocks(t, None, layers=VIT_LAYERS)
        maps = []
        for t in hs:
            a = auto_layer_norm(t[:, 1:], self.dino["norm.weight"], self.dino["norm.bias"], DINO_EPS)
            maps.append(sdh.bilinear(a.reshape(v, h14, w14, -1), h // 8, w // 8, align=True))
        return maps, sdh.bilinear(maps[-1], h // 4, w // 4, align=True)

    def _correlate(  # noqa: PLR0913, PLR0917 - one chunk of reference rows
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
        out = []
        for i in range(v):
            tgt = flat[mx.array(nbr[i])]
            mi, vi, di = mx.array(mat[i]), mx.array(vec[i]), mx.array(depth[i])
            parts = []
            for r0 in range(0, hw, rows):
                part = self._correlate(flat[i, r0 : r0 + rows], xy1[r0 : r0 + rows], tgt, mi, vi, di, (h, w))
                mx.eval(part)
                parts.append(part)
            out.append(parts[0] if len(parts) == 1 else mx.concatenate(parts))
        return mx.stack(out).reshape(v, h, w, -1)

    def _run(
        self, images: mx.array, k_norm: np.ndarray, c2w: np.ndarray, near: np.ndarray, far: np.ndarray
    ) -> tuple[mx.array, mx.array, mx.array]:
        dt, f32 = self.dtype, mx.float32
        v, _, h, w = images.shape
        h4, w4 = h // 4, w // 4
        nbr = neighbours(c2w)
        mat, vec = _geometry(k_norm, c2w, nbr, h, w)
        lo, hi = 1.0 / far.astype(np.float64), 1.0 / near.astype(np.float64)  # inverse depth range per view
        inv = (lo[:, None] + np.linspace(0.0, 1.0, CANDIDATES)[None] * (hi - lo)[:, None]).astype(np.float32)
        depth = (1.0 / inv).astype(np.float32)

        xn = ((images - self.mean) / self.std).transpose(0, 2, 3, 1)  # [V, H, W, 3] float32
        f1, f2, f3 = self.cnn(xn.astype(dt))
        nb = mx.array(nbr)
        mv = self.transformer(f3 + self._position(h4, w4), nb, self._masks(h4, w4, nbr.shape[1]))
        mono, mono4 = self._mono(xn)
        cost = self._cost(mv, nbr, mat, vec, depth)
        x = mx.concatenate([cost.astype(dt), f3, mv, mono4], axis=-1)
        inv_depth, prob4 = self.match(x, mx.array(inv))
        del x, cost, mono4

        img = images.transpose(0, 2, 3, 1).astype(dt)
        lo_, hi_ = (mx.array(a.astype(np.float32)).reshape(v, 1, 1, 1) for a in (lo, hi))
        depths, probs, raws = [], [], []
        for c0 in range(0, v, FRAMES):
            s = slice(c0, c0 + FRAMES)
            cnn = [f1[s], f2[s], f3[s]]
            mono_c = [m[s] for m in mono]
            res = self.depth_up(mono_c, cnn, mv[s], inv_depth[s].astype(dt))
            full = sdh.bilinear(inv_depth[s], h, w, align=True) + res
            d = 1.0 / mx.clip(full, lo_[s], hi_[s])
            p = mx.repeat(mx.repeat(prob4[s], 4, axis=1), 4, axis=2)
            feat = self.feature_up(mono_c, cnn, mv[s], None)
            raws.append(self.gaussians(img[s], d.astype(dt), p.astype(dt), feat).astype(f32))
            depths.append(d[..., 0])
            probs.append(p[..., 0])
        cat = mx.concatenate
        out = (cat(depths) if len(depths) > 1 else depths[0], cat(probs) if len(probs) > 1 else probs[0])
        raw = cat(raws) if len(raws) > 1 else raws[0]
        mx.eval(out, raw)
        return out[0], out[1], raw

    def __call__(
        self, images: mx.array, k_norm: np.ndarray, c2w: np.ndarray, near: np.ndarray, far: np.ndarray
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Views `[V, 3, H, W]` float32 in `[0, 1]` (H, W multiples of 16) and their cameras -> upstream's outputs.

        `k_norm` `[V, 3, 3]` (intrinsics normalised by the image size), `c2w` `[V, 4, 4]`, `near`, `far` `[V]` (numpy):
        returns depth `[V, H, W]`, the match probability `[V, H, W]` and the raw Gaussian head output `[V, H, W, 37]`
        (all float32, evaluated).
        """
        mf.options(half_wino_f32=False)
        return steps(self._run, images, k_norm, c2w, near, far)
