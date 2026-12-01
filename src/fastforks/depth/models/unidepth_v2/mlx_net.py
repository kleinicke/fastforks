"""UniDepth V2 on Apple MLX (`device="mlx"`), channels-last: the DINOv2 ViT-L, the camera head and the pixel decoder.

The maths of `model.Portable` (upstream `UniDepthV2.infer`), for both paths: the camera predicted from the class tokens
(no intrinsics given) and the camera given (its rays replace the predicted ones; upstream still predicts it, then
ignores it, so it is skipped here). Everything from the image to the maps at the input size is MLX operations:

- *Input.* Normalise, zero-pad in the normalised space (to the aspect-ratio bounds) and resize bilinearly to the
  network size (sides multiples of 14) are one gather-and-lerp per axis, the padding folded into the taps (a tap in the
  padding has weight 0).
- *Encoder.* DINOv2 ViT-L (the shared blocks of `fastforks.shared.mlx_vit`, evaluated block by block), no registers; the
  position table of the patch grid is bicubic by output size (as upstream, host side, per grid size). The outputs of
  blocks 6, 12, 18 and 24 each go through the final norm (eps 1e-5, torch's default: not the blocks' 1e-6). The residual
  stream is float32; the weights and GEMM / attention operands are in the run dtype.
- *Camera.* The four class tokens through the adapters, two attention blocks (4 tokens) and a head give
  `[fx, fy, cx, cy]` (`exp` / `sigmoid` in float32, scaled by the network resolution): the intrinsics at network pixels.
- *Rays.* `K^-1 [x + 0.5, y + 0.5, 1]` normalised, at network resolution (float32). They are antialias-resized to the
  token grid and embedded as `sin(angle * 2^k * pi)` of the polar and azimuth angle (float32: the angles reach
  hundreds of radians).
- *Decoder.* Four cross-attention layers (the level's features attend to the ray embedding), then three levels of
  ConvTranspose2d (kernel = stride: one matmul and a depth-to-space), two residual conv units, 1x1 conv and bilinear x2.
  The residual conv units' LayerScale is folded into the second conv.
- *Heads.* Depth and confidence: one LayerNorm (its affine folded into the Linear) and one Linear for both, then
  each: 3x3 reflect conv, bilinear (align_corners=True, the next conv's reflect padding folded in: one Metal pass) to
  the network size, 3x3 conv, LeakyReLU, 1x1 conv; `radius = exp(clip(log depth, -8, 8) + 2)`, points = rays * radius.
  The 3x3 convolution to 32 outputs is run 64 wide (zero filters) in float32: MLX takes its narrow tile there.
  Evaluation points between the convolutions bound the call peak (a convolution's workspace lives until its
  command buffer ends).
  No weight is kept float32 in a float16 run (the ablation is `tests/test_unidepth_v2_mlx.py`).
- *Output.* Points and confidence are resized bilinearly from the network size to the padded size and cropped (one
  gather-and-lerp per axis, the crop folded into the taps); the predicted intrinsics are mapped back per axis.
"""

from __future__ import annotations

import functools
import math
from collections import OrderedDict
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from fastforks._core.mlx import attention, metal_kernel, mx, tuning
from fastforks._core.np_checkpoint import f64
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.mlx_resize import antialias_weights, bicubic_host
from fastforks.shared.mlx_vit import PATCH, blocks, dinov2_params, gelu

if TYPE_CHECKING:
    import torch

__all__ = ["LAYOUT", "PATCH", "Engine", "fp32", "net_intrinsics", "prepare"]

LAYOUT = "unidepth-v2-v2"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
HEADS = 16  # attention heads of ViT-L
DEPTH = 24  # blocks of ViT-L
OUTPUT_LAYERS = (6, 12, 18, 24)  # 1-based blocks whose outputs the decoder reads
NORM_EPS = 1e-5  # the encoder's final norm and every norm of the decoder (torch's default)
BLOCK_EPS = 1e-6  # the encoder's blocks
WIDTH = 512  # decoder width
LAST = 128  # channels of the decoder's last level (the heads' input)
ATTN_HEADS = 8  # decoder heads
BANDS = 256  # Fourier bands per angle
SLOPE = 0.01  # LeakyReLU
LEVELS = 3  # decoder upsampling levels
TABLES = 4  # position tables kept (one per grid size, least recently used dropped)
GEOMETRIES = 4  # tap sets kept (one per input size)
_HOST = ("pos.cls", "pos.grid", "patch.bias")  # float32 arrays for the position tables


def fp32(k: str) -> bool:
    """Parameters the conversion cache stores float32 whatever the run dtype: the host tables of the position grid."""
    return k in _HOST


# ------------------------------------------------------------------------------------------------ conversion
def _a(v: np.ndarray) -> mx.array:
    return mx.array(np.ascontiguousarray(v, dtype=np.float32))


def _conv(out: dict[str, mx.array], k: str, w: np.ndarray, b: np.ndarray) -> None:
    """A convolution as `[O, kh, kw, I]`."""
    out[k + ".weight"] = _a(w.transpose(0, 2, 3, 1))
    out[k + ".bias"] = _a(b)


def _linear(out: dict[str, mx.array], k: str, src: dict[str, np.ndarray], s: str) -> None:
    out[k + ".weight"] = _a(src[s + ".weight"].T)
    out[k + ".bias"] = _a(src[s + ".bias"])


def _norm(out: dict[str, mx.array], k: str, src: dict[str, np.ndarray], s: str) -> None:
    out[k + ".weight"] = _a(src[s + ".weight"])
    out[k + ".bias"] = _a(src[s + ".bias"])


def _w_mlp(
    out: dict[str, mx.array], k: str, src: dict[str, np.ndarray], s: str, gamma: np.ndarray | float = 1.0
) -> None:
    """`MLP` (LayerNorm, Linear, GELU, Linear) `s` as `k.norm`, `k.fc1`, `k.fc2`; `gamma`: a LayerScale folded in."""
    _norm(out, k + ".norm", src, s + ".norm")
    _linear(out, k + ".fc1", src, s + ".proj1")
    out[k + ".fc2.weight"] = _a(src[s + ".proj2.weight"].T * gamma)
    out[k + ".fc2.bias"] = _a(src[s + ".proj2.bias"] * gamma)


def _w_attention(out: dict[str, mx.array], k: str, src: dict[str, np.ndarray], s: str, *, scaled: bool) -> None:
    """`AttentionBlock` `s` (bias-free q / kv / out) as `k.*`; `scaled`: the two LayerScales are folded in."""
    g1, g2 = (src[s + ".ls1.gamma"], src[s + ".ls2.gamma"]) if scaled else (1.0, 1.0)
    _norm(out, k + ".nx", src, s + ".norm_attnx")
    _norm(out, k + ".nc", src, s + ".norm_attnctx")
    out[k + ".q"] = _a(src[s + ".q.weight"].T)
    out[k + ".kv"] = _a(src[s + ".kv.weight"].T)
    out[k + ".out"] = _a(src[s + ".out.weight"].T * g1)
    _w_mlp(out, k + ".mlp", src, s + ".mlp", g2)


def prepare(state: dict[str, torch.Tensor]) -> dict[str, mx.array]:
    """Checkpoint tensors (upstream names) -> the float32 arrays `Engine` uses."""
    vit = {k.removeprefix("pixel_encoder."): state.pop(k) for k in list(state) if k.startswith("pixel_encoder.")}
    vit.pop("register_tokens")  # unused: no register tokens
    vit.pop("mask_token")
    out = dinov2_params(vit, PATCH)
    s = {k.removeprefix("pixel_decoder."): f64(v) for k, v in state.items()}
    state.clear()
    for i in range(len(OUTPUT_LAYERS)):
        _linear(out, f"in{i}", s, f"input_adapter.input_adapters.{i}")
        _linear(out, f"cam.tok{i}", s, f"camera_token_adapter.input_adapters.{i}")
    cam = "camera_layer"
    _w_mlp(out, "cam.project", s, f"{cam}.project")
    _w_mlp(out, "cam.pinhole", s, f"{cam}.out_pinhole")
    out["cam.pos"] = _a(s[f"{cam}.latents_pos"])
    for j in (1, 2):
        _w_attention(out, f"cam.a{j}", s, f"{cam}.aggregate{j}", scaled=True)
    d = "depth_layer"
    for i in range(len(OUTPUT_LAYERS)):
        _w_attention(out, f"prompt{i}", s, f"{d}.prompt_camera.{i}.layers.0", scaled=False)
    _linear(out, "latents", s, f"{d}.to_latents")
    for i in range(LEVELS):
        t = s[f"{d}.process_features.{i}.weight"]  # ConvTranspose2d [I, O, k, k] -> [I, (a, b, O)]
        out[f"pf{i}.weight"] = _a(t.transpose(0, 2, 3, 1).reshape(t.shape[0], -1))
        out[f"pf{i}.bias"] = _a(np.tile(s[f"{d}.process_features.{i}.bias"], t.shape[2] * t.shape[3]))
        for j in range(2):  # the residual conv units: gamma folded into the second conv
            r = f"{d}.ups.{i}.convs.{j}"
            _conv(out, f"up{i}.{j}.c1", s[r + ".conv1.weight"], s[r + ".conv1.bias"])
            gamma = s[r + ".gamma"].reshape(-1)
            _conv(
                out, f"up{i}.{j}.c2", s[r + ".conv2.weight"] * gamma[:, None, None, None], s[r + ".conv2.bias"] * gamma
            )
        out[f"up{i}.out.weight"] = _a(s[f"{d}.ups.{i}.up.0.weight"][:, :, 0, 0].T)
        out[f"up{i}.out.bias"] = _a(s[f"{d}.ups.{i}.up.0.bias"])
    lin: list[tuple[np.ndarray, np.ndarray]] = []
    for name, mlp, lr, hr in (
        ("depth", "depth_mlp.2", "to_depth_lr", "to_depth_hr"),
        ("conf", "confidence_mlp", "to_confidence_lr", "to_confidence_hr"),
    ):
        gamma, beta = s[f"{d}.{mlp}.0.weight"], s[f"{d}.{mlp}.0.bias"]  # the norm's affine folded into the Linear
        w = s[f"{d}.{mlp}.1.weight"].T  # [in, out]
        lin.append((gamma[:, None] * w, beta @ w + s[f"{d}.{mlp}.1.bias"]))
        _conv(out, f"{name}.lr", s[f"{d}.{lr}.weight"], s[f"{d}.{lr}.bias"])
        _conv(out, f"{name}.hr", s[f"{d}.{hr}.0.weight"], s[f"{d}.{hr}.0.bias"])
        out[f"{name}.last.weight"] = _a(s[f"{d}.{hr}.2.weight"][:, :, 0, 0].T)
        out[f"{name}.last.bias"] = _a(s[f"{d}.{hr}.2.bias"])
    out["heads.lin.weight"] = _a(
        np.concatenate([w for w, _ in lin], axis=1)
    )  # both heads' first Linear: [128, 2 * 128]
    out["heads.lin.bias"] = _a(np.concatenate([b for _, b in lin]))
    return out


# ------------------------------------------------------------------------------------------------ host side
def net_intrinsics(k: np.ndarray, paddings: tuple[int, int, int, int], scales: tuple[float, float]) -> np.ndarray:
    """Given intrinsics `[B, 3, 3]` in input pixels -> in network pixels (upstream `PinholeCamera.crop().resize()`)."""
    k = np.array(k, dtype=np.float32)
    k[..., 0, 2] -= np.float32(-paddings[0] - 0.5)
    k[..., 1, 2] -= np.float32(-paddings[2] - 0.5)
    k[..., 0, :] *= np.float32(scales[0])
    k[..., 1, :] *= np.float32(scales[1])
    return k


def fourier_scales(grid: tuple[int, int]) -> np.ndarray:
    """The band frequencies `2 ** linspace(0, log2(max(grid) // 2), 256)` `[256]` (float32)."""
    return (2.0 ** np.linspace(0.0, math.log2(max(grid) // 2), BANDS)).astype(np.float32)


@functools.lru_cache(maxsize=64)
def _taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear (`align_corners=False`) taps of one axis: `(i0, i1, weight of i1)`, as torch computes them (fp32)."""
    scale = np.float32(n_in) / np.float32(n_out)
    pos = np.arange(n_out, dtype=np.float32) + np.float32(0.5)
    src = np.maximum(
        (np.asarray(scale, np.float64) * pos - 0.5).astype(np.float32), np.float32(0)
    )  # torch fuses the multiply-add
    i0 = np.minimum(np.floor(src).astype(np.int32), n_in - 1)
    return i0, np.minimum(i0 + 1, n_in - 1), (src - i0).astype(np.float32)


class Taps(NamedTuple):
    """Two gather indices and their weights along one axis (`lerp`)."""

    i0: mx.array
    i1: mx.array
    w0: mx.array
    w1: mx.array


def _tap_arrays(i0: np.ndarray, i1: np.ndarray, w0: np.ndarray, w1: np.ndarray) -> Taps:
    return Taps(mx.array(i0.astype(np.int32)), mx.array(i1.astype(np.int32)), mx.array(w0), mx.array(w1))


def resize_taps(  # noqa: PLR0913 - the line, the crop and the pad of one axis
    n_in: int, n_out: int, *, lo: int = 0, size: int | None = None, pad: int = 0, outer: int | None = None
) -> Taps:
    """`F.interpolate(mode="bilinear", align_corners=False)` of `n_in` samples to `n_out`, a crop and a pad folded in.

    The padded line has `outer` samples, the source `n_in` of them from `pad` on (zeros elsewhere: a tap there has
    weight 0); the result is cropped to `size` samples from `lo` on.
    """
    outer = n_in if outer is None else outer
    i0, i1, t = _taps(outer, n_out) if outer != n_in or pad else _taps(n_in, n_out)
    if size is not None:
        i0, i1, t = i0[lo : lo + size], i1[lo : lo + size], t[lo : lo + size]
    j0, j1 = i0 - pad, i1 - pad
    w0 = np.where((j0 >= 0) & (j0 < n_in), np.float32(1) - t, np.float32(0)).astype(np.float32)
    w1 = np.where((j1 >= 0) & (j1 < n_in), t, np.float32(0)).astype(np.float32)
    return _tap_arrays(np.clip(j0, 0, n_in - 1), np.clip(j1, 0, n_in - 1), w0, w1)


def lerp(x: mx.array, taps: Taps, axis: int) -> mx.array:
    """`x` resampled along `axis` by two taps: `w0 * x[i0] + w1 * x[i1]`."""
    shape = [1] * x.ndim
    shape[axis] = -1
    w0, w1 = taps.w0.reshape(shape).astype(x.dtype), taps.w1.reshape(shape).astype(x.dtype)
    return mx.take(x, taps.i0, axis=axis) * w0 + mx.take(x, taps.i1, axis=axis) * w1


@functools.lru_cache(maxsize=64)
def _matrix(n_in: int, n_out: int) -> np.ndarray:
    """Dense linear-interpolation matrix `[n_out, n_in]` (float32) of one axis (`align_corners=False`)."""
    i0, i1, t = _taps(n_in, n_out)
    m = np.zeros((n_out, n_in), np.float32)
    rows = np.arange(n_out)
    np.add.at(m, (rows, i0), 1 - t)
    np.add.at(m, (rows, i1), t)
    return m


def bilinear(x: mx.array, h: int, w: int) -> mx.array:
    """`F.interpolate(mode="bilinear", align_corners=False)` of `[B, H, W, C]` to `[B, h, w, C]` (width by gathers)."""
    b, h0, w0, c = x.shape
    if w != w0:
        i0, i1, t = _taps(w0, w)
        a = mx.take(x, mx.array(i0), axis=2)
        x = a + (mx.take(x, mx.array(i1), axis=2) - a) * mx.array(t.reshape(1, 1, w, 1)).astype(x.dtype)
    if h != h0:
        x = (mx.array(_matrix(h0, h)).astype(x.dtype) @ x.reshape(b, h0, w * c)).reshape(b, h, w, c)
    return x


class Geometry(NamedTuple):
    """The host-built tables of one input size: resize taps, ray grid and the antialias matrices to the token grid."""

    rows: Taps  # input -> padded -> network, height
    cols: Taps
    back_rows: Taps  # network -> padded -> cropped, height
    back_cols: Taps
    ys: mx.array  # pixel centres of the network grid `[nh]`, `[nw]`
    xs: mx.array
    ah: mx.array  # antialiased bilinear matrices network -> token grid `[h, nh]`, `[w, nw]`
    aw: mx.array
    scales: mx.array
    cd: float  # the camera's scalars: 0.7 * diagonal, width, height (network pixels), rounded to float32
    cw: float
    ch: float


# ------------------------------------------------------------------------------------------------ network
def _pad(x: mx.array) -> mx.array:
    """Reflect padding by one of `[B, H, W, C]`."""
    x = mx.concatenate([x[:, 1:2], x, x[:, -2:-1]], axis=1)
    return mx.concatenate([x[:, :, 1:2], x, x[:, :, -2:-1]], axis=2)


@functools.partial(mx.compile, shapeless=True)
def _lrelu(x: mx.array) -> mx.array:
    """LeakyReLU (one fused kernel)."""
    return mx.maximum(x, x * SLOPE)


@functools.partial(mx.compile, shapeless=True)
def _bias_lrelu(x: mx.array, b: mx.array) -> mx.array:
    return _lrelu(x + b)


@functools.partial(mx.compile, shapeless=True)
def _residual(x: mx.array, y: mx.array, b: mx.array) -> mx.array:
    return x + y + b


def _lin(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    return mx.addmm(p[k + ".bias"], x, p[k + ".weight"])


def _ln(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    return auto_layer_norm(x, p[k + ".weight"], p[k + ".bias"], NORM_EPS)


def _mlp(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """LayerNorm, Linear, GELU, Linear."""
    return _lin(p, k + ".fc2", gelu(_lin(p, k + ".fc1", _ln(p, k + ".norm", x))))


def _block(
    p: dict[str, mx.array], k: str, x: mx.array, ctx: mx.array | None = None, pos: mx.array | None = None
) -> mx.array:
    """`AttentionBlock` `k` on `x` `[B, N, 512]` attending to `ctx` `[B, M, 512]` (default `x`): x + attn, x + mlp.

    The context's norm runs in the dtype of the norm's weights (`fp32`: the ray embedding is float32).
    """
    dt = p[k + ".q"].dtype
    b, n, _ = x.shape
    q = _ln(p, k + ".nx", x) @ p[k + ".q"]
    if pos is not None:
        q = q + pos
    c = _ln(p, k + ".nc", x if ctx is None else ctx).astype(dt)
    kv = (c @ p[k + ".kv"]).reshape(b, c.shape[1], 2, ATTN_HEADS, -1).transpose(2, 0, 3, 1, 4)
    q = q.reshape(b, n, ATTN_HEADS, -1).transpose(0, 2, 1, 3)
    o = attention(q, kv[0], kv[1], scale=q.shape[-1] ** -0.5)
    x = x + o.transpose(0, 2, 1, 3).reshape(b, n, -1) @ p[k + ".out"]
    return x + _mlp(p, k + ".mlp", x)


def encode(p: dict[str, mx.array], t: mx.array) -> list[mx.array]:
    """Tokens `[B, 1 + N, 1024]` (float32) -> the normed tokens after blocks 6, 12, 18 and 24 (float32)."""
    _, hs = blocks(p, DEPTH, HEADS, BLOCK_EPS, t, OUTPUT_LAYERS, bounded=True)
    return [auto_layer_norm(h, p["norm.weight"], p["norm.bias"], NORM_EPS) for h in hs]


def camera(p: dict[str, mx.array], cls: list[mx.array]) -> mx.array:
    """The four class tokens `[B, 1024]` -> the camera head's `[B, 4]` (float32, before `exp` / `sigmoid`)."""
    dt = p["cam.tok0.weight"].dtype
    x = mx.stack([_lin(p, f"cam.tok{i}", c.astype(dt)) for i, c in enumerate(cls)], axis=1)  # [B, 4, 512]
    x = _mlp(p, "cam.project", x)
    for j in (1, 2):
        x = _block(p, f"cam.a{j}", x, pos=p["cam.pos"])
    return _mlp(p, "cam.pinhole", x)[..., 0]


def camera_scalars(nh: int, nw: int) -> tuple[float, float, float]:
    """The scalars of `fill_intrinsics` at network size `nh x nw`: 0.7 * diagonal, width, height (float32 values)."""
    return float(np.float32(0.7 * (nh**2 + nw**2) ** 0.5)), float(np.float32(nw)), float(np.float32(nh))


def fill_intrinsics(x: mx.array, cd: float, cw: float, ch: float) -> tuple[mx.array, ...]:
    """`[B, 4]` -> `fx, fy, cx, cy` in network pixels, each `[B]`."""
    x = x.astype(mx.float32)
    return mx.exp(x[:, 0]) * cd, mx.exp(x[:, 1]) * cd, mx.sigmoid(x[:, 2]) * cw, mx.sigmoid(x[:, 3]) * ch


def inverse(fx: mx.array, fy: mx.array, cx: mx.array, cy: mx.array) -> mx.array:
    """`K^-1` `[B, 3, 3]` of `K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`."""
    zero, one = mx.zeros_like(fx), mx.ones_like(fx)
    rows = [[1 / fx, zero, -cx / fx], [zero, 1 / fy, -cy / fy], [zero, zero, one]]
    return mx.stack([mx.stack(r, axis=-1) for r in rows], axis=1)


def rays(kinv: mx.array, xs: mx.array, ys: mx.array) -> mx.array:
    """The unit rays `[B, nh, nw, 3]` of the pixel centres `xs` `[nw]`, `ys` `[nh]` (float32)."""

    def row(i: int) -> mx.array:
        k = kinv[:, i]
        return (k[:, 0, None, None] * xs + k[:, 1, None, None] * ys[:, None]) + k[:, 2, None, None]

    r = mx.stack([row(0), row(1), row(2)], axis=-1)
    r = r / mx.maximum(r[..., 2:3], 1e-4)
    return r / mx.maximum(mx.sqrt(mx.sum(r * r, axis=-1, keepdims=True)), 1e-4)


def embed_rays(r: mx.array, ah: mx.array, aw: mx.array, scales: mx.array) -> mx.array:
    """Rays `[B, nh, nw, 3]` -> the Fourier embedding of their angles on the token grid `[B, h * w, 512]` (float32)."""
    b, nh = r.shape[:2]
    y = aw @ r  # [B, nh, w, 3]: antialiased bilinear resize
    w = y.shape[2]
    y = (ah @ y.reshape(b, nh, w * 3)).reshape(b, ah.shape[0], w, 3)
    y = y / mx.maximum(mx.sqrt(mx.sum(y * y, axis=-1, keepdims=True)), 1e-4)
    x, yy, z = y[..., 0], y[..., 1], y[..., 2]
    polar = mx.arccos(mx.clip(z, -1.0, 1.0))
    x_clipped = mx.maximum(mx.abs(x), 1e-3) * (2 * (x >= 0).astype(mx.float32) - 1)
    azimuth = mx.arctan2(yy, x_clipped)
    ang = mx.stack([polar, azimuth], axis=-1)[..., None]  # [B, h, w, 2, 1]
    return mx.sin(ang * scales * math.pi).reshape(b, -1, 2 * BANDS)


def _rcu(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """`x + gamma * conv2(lrelu(conv1(lrelu(x))))` (zero padding, gamma folded into `c2`)."""
    y = _bias_lrelu(mx.conv2d(_lrelu(x), p[k + ".c1.weight"], padding=1), p[k + ".c1.bias"])
    mx.eval(y)  # a convolution's workspace lives until its command buffer ends: one at a time
    return _residual(x, mx.conv2d(y, p[k + ".c2.weight"], padding=1), p[k + ".c2.bias"])


def convt(x: mx.array, weight: mx.array, bias: mx.array, stride: int) -> mx.array:
    """`ConvTranspose2d` with kernel = stride of `[B, H, W, C]`: one matmul and a depth-to-space."""
    b, h, w, c = x.shape
    y = mx.addmm(bias, x.reshape(b * h * w, c), weight)
    return y.reshape(b, h, w, stride, stride, -1).transpose(0, 1, 3, 2, 4, 5).reshape(b, h * stride, w * stride, -1)


def decode(p: dict[str, mx.array], feats: list[mx.array], emb: mx.array, grid: tuple[int, int]) -> mx.array:
    """Adapted features (4 x `[B, h * w, 512]`) and the ray embedding -> the last level `[B, 8h, 8w, 128]`."""
    b, (h, w) = feats[0].shape[0], grid
    cond = [_block(p, f"prompt{i}", f, emb) for i, f in enumerate(feats)]
    z = _lin(p, "latents", cond[0]).reshape(b, h, w, WIDTH)
    for i in range(LEVELS):
        z = z + convt(cond[i + 1].reshape(b, h, w, -1), p[f"pf{i}.weight"], p[f"pf{i}.bias"], 2**i)
        for j in range(2):
            z = _rcu(p, f"up{i}.{j}", z)
        z = bilinear(_lin(p, f"up{i}.out", z), z.shape[1] * 2, z.shape[2] * 2)
        mx.async_eval(z)
    return z


# One thread per `L` channels of an output pixel; `align_corners=True` taps, then the reflect padding by one of the next
# convolution folded in (padded sample `j` reads sample `reflect(j - 1)`). Four taps in the storage dtype, blended in
# float32.
_RESIZE_SOURCE = """
    uint H = x_shape[1], W = x_shape[2], C = x_shape[3], OH = dims[0], OW = dims[1], PH = OH + 2, PW = OW + 2;
    uint lanes = C / L, tid = thread_position_in_grid.x, lane = tid % lanes, pix = tid / lanes;
    uint px = pix % PW, py = (pix / PW) % PH, n = pix / (PW * PH);
    uint ox = px == 0 ? 1 : (px == PW - 1 ? OW - 2 : px - 1), oy = py == 0 ? 1 : (py == PH - 1 ? OH - 2 : py - 1);
    float sy = float(H - 1) / float(OH - 1), sx = float(W - 1) / float(OW - 1);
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


def resize_padded(x: mx.array, h: int, w: int) -> mx.array:
    """`F.pad(F.interpolate(x, (h, w), "bilinear", align_corners=True), (1, 1, 1, 1), "reflect")` of `[B, H, W, C]`."""
    global _RESIZE  # noqa: PLW0603 - one kernel object
    n, _, _, c = x.shape
    if n > 1 and (h + 2) * (w + 2) * c * n >= 2**32:  # the kernel indexes with 32-bit `uint`
        half = n // 2
        return mx.concatenate([resize_padded(x[:half], h, w), resize_padded(x[half:], h, w)])
    if _RESIZE is None:
        _RESIZE = metal_kernel(
            name="unidepth_v2_resize", input_names=["x", "dims"], output_names=["out"], source=_RESIZE_SOURCE
        )
    lane = math.gcd(c, tuning().warp_lane)
    return _RESIZE(inputs=[x, mx.array([h, w], dtype=mx.uint32)], template=[("T", x.dtype), ("L", lane)],
                   grid=(n * (h + 2) * (w + 2) * (c // lane), 1, 1), threadgroup=(tuning().threadgroup, 1, 1),
                   output_shapes=[(n, h + 2, w + 2, c)], output_dtypes=[x.dtype])[0]  # fmt: skip


def head_inputs(p: dict[str, mx.array], z: mx.array, *, confidence: bool) -> list[mx.array]:
    """The heads' LayerNorm + Linear (one pass for both) on the last level `[B, 8h, 8w, 128]`: one map per head."""
    w, b = p["heads.lin.weight"], p["heads.lin.bias"]
    if not confidence:
        w, b = w[:, :LAST], b[:LAST]
    n = auto_layer_norm(z, None, None, NORM_EPS)  # the affine is in the Linear
    y = mx.addmm(b, n.reshape(-1, z.shape[-1]), w).reshape(*z.shape[:-1], -1)
    return [y[..., :LAST], y[..., LAST:]][: 2 if confidence else 1]


def head(p: dict[str, mx.array], k: str, y: mx.array, net: tuple[int, int]) -> mx.array:
    """3x3 reflect conv, resize to the network size, conv, LeakyReLU, 1x1 conv on a head input: `[B, nh, nw, 1]`."""
    y = mx.conv2d(_pad(y), p[k + ".lr.weight"]) + p[k + ".lr.bias"]
    mx.eval(y)  # the convolutions' workspaces: one command buffer each
    y = resize_padded(y, *net)  # align_corners=True, with the reflect padding of the next conv folded in
    y = _bias_lrelu(mx.conv2d(y, p[k + ".hr.weight"]), p[k + ".hr.bias"])
    return _lin(p, k + ".last", y).astype(mx.float32)


# ------------------------------------------------------------------------------------------------ engine
class Engine:
    """The MLX network of one loaded model: converted weights and the per-size tables."""

    def __init__(self, p32: dict[str, mx.array], dtype: str) -> None:
        """Split the arrays of `prepare` (as the conversion cache stored them, `p32`, emptied) by dtype."""
        self.dtype = getattr(mx, dtype)
        host = {k: np.array(p32.pop(k)) for k in _HOST}
        self.cls, self.pos, self.bias = host["pos.cls"], host["pos.grid"], host["patch.bias"]
        self.p = {k: v if fp32(k) else v.astype(self.dtype) for k, v in p32.items()}
        if dtype == "float32":  # MLX's 3x3 convolution takes its narrow tile for 32 outputs: 64 (zeros) are faster
            for name in ("depth", "conf"):
                k = f"{name}.hr"
                extra = 64 - self.p[k + ".weight"].shape[0]
                self.p[k + ".weight"] = mx.pad(self.p[k + ".weight"], [(0, extra), (0, 0), (0, 0), (0, 0)])
                self.p[k + ".bias"] = mx.pad(self.p[k + ".bias"], [(0, extra)])
                self.p[f"{name}.last.weight"] = mx.pad(self.p[f"{name}.last.weight"], [(0, extra), (0, 0)])
        p32.clear()
        mx.eval(self.p)
        self.tables: OrderedDict[tuple[int, int], mx.array] = OrderedDict()
        self.geometries: OrderedDict[tuple, Geometry] = OrderedDict()

    def _table(self, rows: int, cols: int) -> mx.array:
        """The embedding table `[1 + rows * cols, C]` (float32) of a token grid: class, patch positions + patch bias."""
        key = (rows, cols)
        if key not in self.tables:
            grid = self.pos
            side = math.isqrt(grid.shape[0])
            if (rows, cols) != (side, side):  # upstream: bicubic by output size, no antialias, no offset
                g = np.ascontiguousarray(grid.reshape(1, side, side, -1).transpose(0, 3, 1, 2))
                grid = bicubic_host(g, (rows, cols))[0].transpose(1, 2, 0).reshape(rows * cols, -1)
            self.tables[key] = mx.array(np.concatenate([self.cls, grid + self.bias]))
            mx.eval(self.tables[key])
            while len(self.tables) > TABLES:
                self.tables.popitem(last=False)
        self.tables.move_to_end(key)
        return self.tables[key]

    def _geometry(
        self, size: tuple[int, int], paddings: tuple[int, int, int, int], padded: tuple[int, int], net: tuple[int, int]
    ) -> Geometry:
        key = (size, paddings, padded, net)
        if key not in self.geometries:
            (h, w), (pl, pr, pt, pb), (hp, wp), (nh, nw) = size, paddings, padded, net
            grid = (nh // PATCH, nw // PATCH)
            self.geometries[key] = Geometry(
                rows=resize_taps(h, nh, pad=pt, outer=hp),
                cols=resize_taps(w, nw, pad=pl, outer=wp),
                back_rows=resize_taps(nh, hp, lo=pt, size=hp - pt - pb),
                back_cols=resize_taps(nw, wp, lo=pl, size=wp - pl - pr),
                ys=mx.array(np.arange(nh, dtype=np.float32) + np.float32(0.5)),
                xs=mx.array(np.arange(nw, dtype=np.float32) + np.float32(0.5)),
                ah=mx.array(antialias_weights(nh, grid[0], "bilinear")),
                aw=mx.array(antialias_weights(nw, grid[1], "bilinear")),
                scales=mx.array(fourier_scales(grid)),
                **dict(zip(("cd", "cw", "ch"), camera_scalars(nh, nw), strict=True)),
            )
            while len(self.geometries) > GEOMETRIES:
                self.geometries.popitem(last=False)
        self.geometries.move_to_end(key)
        return self.geometries[key]

    def _tokens(self, x: mx.array, table: mx.array) -> mx.array:
        """Network input `[B, nh, nw, 3]` (normalised) -> the ViT's tokens `[B, 1 + N, C]` (float32)."""
        b, nh, nw, c = x.shape
        t = x.astype(self.dtype).reshape(b, nh // PATCH, PATCH, nw // PATCH, PATCH, c).transpose(0, 1, 3, 2, 4, 5)
        t = t.reshape(b, -1, PATCH * PATCH * c) @ self.p["patch.weight"]
        t = t.astype(mx.float32) + table[1:]
        return mx.concatenate([mx.broadcast_to(table[:1], (b, 1, table.shape[1])), t], axis=1)

    def __call__(  # noqa: PLR0913, PLR0917 - the input's pieces
        self,
        image: np.ndarray,
        paddings: tuple[int, int, int, int],
        padded: tuple[int, int],
        net: tuple[int, int],
        k_net: np.ndarray | None,
        mean: tuple[float, ...],
        std: tuple[float, ...],
        *,
        confidence: bool,
    ) -> dict[str, mx.array]:
        """Image `[B, 3, H, W]` float32 in `[0, 1]` -> `points`, `depth`, `confidence`, `intrinsics` (lazy).

        `k_net`: the given intrinsics in network pixels (`net_intrinsics`), or `None` for the predicted camera.
        """
        b, _, h, w = image.shape
        (nh, nw), (pl, _, pt, _) = net, paddings
        sx, sy = nw / padded[1], nh / padded[0]
        g = self._geometry((h, w), paddings, padded, net)
        grid = (nh // PATCH, nw // PATCH)

        x = mx.array(image).transpose(0, 2, 3, 1)  # NHWC
        x = (x - mx.array(np.asarray(mean, np.float32))) / mx.array(np.asarray(std, np.float32))
        x = lerp(lerp(x, g.rows, 1), g.cols, 2)  # the zero padding and the resize in the taps
        outs = encode(self.p, self._tokens(x, self._table(*grid)))
        dt = self.dtype
        feats = [_lin(self.p, f"in{i}", o[:, 1:].astype(dt)) for i, o in enumerate(outs)]

        fit: tuple[mx.array, ...] | None = None  # the predicted camera
        if k_net is None:
            fit = fill_intrinsics(camera(self.p, [o[:, 0] for o in outs]), g.cd, g.cw, g.ch)
            kinv = inverse(*fit)
        else:
            kinv = mx.array(np.linalg.inv(k_net.astype(np.float64)).astype(np.float32))
        r = rays(kinv, g.xs, g.ys)
        emb = embed_rays(r, g.ah, g.aw, g.scales)
        z = decode(self.p, feats, emb, grid)

        inputs = head_inputs(self.p, z, confidence=confidence)
        logd = head(self.p, "depth", inputs[0], net)
        maps = [r * mx.exp(mx.clip(logd, -8.0, 8.0) + 2.0)]
        if confidence:
            maps.append(mx.exp(mx.clip(head(self.p, "conf", inputs[1], net), -8.0, 8.0)))
        y = lerp(lerp(mx.concatenate(maps, axis=-1), g.back_rows, 1), g.back_cols, 2)
        out = {"points": y[..., :3], "depth": y[..., 2]}
        if confidence:
            out["confidence"] = y[..., 3]
        if fit is not None:
            fx, fy, cx, cy = fit
            k = mx.stack(
                [mx.stack([fx, mx.zeros_like(fx), cx], axis=-1), mx.stack([mx.zeros_like(fx), fy, cy], axis=-1)], axis=1
            )
            k = mx.concatenate([k, mx.broadcast_to(mx.array([0.0, 0.0, 1.0]), (b, 1, 3))], axis=1)
            scale = mx.array(np.array([[1 / sx] * 3, [1 / sy] * 3, [1.0] * 3], np.float32))
            out["intrinsics"] = k * scale - mx.array(
                np.array([[0, 0, pl + 0.5], [0, 0, pt + 0.5], [0, 0, 0]], np.float32)
            )
        return out
