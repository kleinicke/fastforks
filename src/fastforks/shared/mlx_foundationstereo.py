"""FoundationStereo on Apple MLX: hand-written channels-last forward of `inference.forward_fast` (one pair).

The `foundationstereo` family's network (`stereo.models.foundationstereo.net.inference`); `c_foundationstereo`
subclasses its `Engine` for NVIDIA TAO's variant.

Pieces (NHWC maps, NDHWC volumes):
- features: the DINOv2 + DPT trunk of `shared.depth_anything_v2.mlx_net` (through `output_conv1`) and an EdgeNeXt-small
  U-Net (stem, conv blocks, split-transpose blocks with cross-covariance attention), both images in one batch.
- cost volume: group-wise correlation (float32, normalised features) and the concatenation volume enter `corr_stem`'s
  1x1x1 convolution folded: the left half is a per-pixel term broadcast over disparities, the right half a shifted
  per-pixel term, the correlation an 8 -> C matmul. The 32-channel volume is never built.
- the hourglass with its (1,3,3) / (17,1,1) convolutions as 2-D ones, the disparity transformer (`_core.mlx.attention`),
  the classifier and soft-argmin; the full-resolution volume stages run in row strips with halos, each evaluated.
- context network, the selective-GRU loop (one compiled step per iteration) on `igev_blocks.mlx_blocks.GeoLookup`,
  and the learned context upsampling.

Prepared once at conversion (numpy, float64, stored in the run dtype): batch norms folded, weights in MLX layouts,
GRU z / r convolutions fused. float16: activations fp16; norm statistics, softmaxes, the correlations, the regression
and the disparity float32.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from fastforks._core.mlx import attention, mx, tuning
from fastforks.kernels.graph_mlx.ops import auto_layer_norm, depthwise, gwc_volume
from fastforks.shared.depth_anything_v2 import mlx_net as dav2
from fastforks.shared.igev_blocks.mlx_blocks import (
    GeoLookup,
    context_upsample,
    deconv,
    inorm,
    interp,
    leaky,
    pool2x,
    relu,
)
from fastforks.shared.mlx_resize import bicubic
from fastforks.shared.mlx_vit import dinov2_layers, dinov2_table

LAYOUT = "v2"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
GROUPS = 8  # group-wise correlation groups
EDGE_DIMS = (48, 96, 160, 304)
EDGE_DEPTHS = (3, 3, 9, 3)
EDGE_SCALES = (2, 2, 3, 4)
EDGE_HEADS = 8
RADIUS, LEVELS = 4, 2
DINO = "feature.dino.depth_anything."
HOST = tuple("dino." + k for k in dav2.HOST)
SQRT1_2 = 0.7071067811865476
DECONV = (1, 2, 3, 0)  # torch ConvTranspose2d `[I, O, kh, kw]` -> MLX `[O, kh, kw, I]`


def fp32(k: str) -> bool:
    """Parameters stored float32 whatever the run dtype."""
    return k in HOST or k.startswith("pe.")


# ------------------------------------------------------------------------------------------------ conversion
def positions(length: int, dim: int) -> np.ndarray:
    """`PositionalEmbedding.pe[0]`: `[length, dim]` sinusoids."""
    pos = np.arange(length, dtype=np.float32)[:, None]
    div = np.exp(np.arange(0, dim, 2, dtype=np.float32) * np.float32(-np.log(10000.0) / dim))[None]
    pe = np.zeros((length, dim), np.float32)
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


def prepare(state: dict[str, Any], max_disp: int) -> dict[str, mx.array]:  # noqa: C901, PLR0912, PLR0915
    """Checkpoint tensors (upstream `FoundationStereo` names) -> the float32 arrays the forward uses."""
    sub = {k.removeprefix(DINO): state.pop(k) for k in list(state) if k.startswith(DINO)}
    out = {"dino." + k: v for k, v in dav2.prepare(sub).items() if not k.startswith(("head.out2", "head.out3"))}
    sd = {k: v.double().numpy() for k, v in state.items() if not k.endswith("num_batches_tracked")}

    def put(k: str, v: np.ndarray) -> None:
        out[k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    def bn(k: str) -> tuple[np.ndarray, np.ndarray]:
        s = sd[k + ".weight"] / np.sqrt(sd[k + ".running_var"] + 1e-5)
        return s, sd[k + ".bias"] - sd[k + ".running_mean"] * s

    def conv(dst: str, src: str, norm: str | None = None, *, layout: tuple[int, ...] | None = None) -> None:
        w = sd[src + ".weight"]
        b = sd.get(src + ".bias", np.zeros(w.shape[1 if layout == DECONV else 0]))  # transposed: [I, O, kh, kw]
        if layout == DECONV and norm is not None:  # pragma: no cover - the 2-D transposed ones carry no batch norm
            raise ValueError(src)
        if norm is not None and norm + ".running_mean" in sd:  # absent: an instance norm (TAO), kept in the forward
            s, t = bn(norm)
            w, b = w * s.reshape(-1, *([1] * (w.ndim - 1))), b * s + t
        put(dst + ".w", w.transpose(layout or (0, *range(2, w.ndim), 1)))
        put(dst + ".b", b)

    def reduced(dst: str, src: str) -> None:  # Conv3dNormActReduced: (1,3,3) and (17,1,1) as 2-D convolutions
        conv(dst + ".a", src + ".conv1.0", src + ".conv1.1")
        conv(dst + ".b", src + ".conv2.0", src + ".conv2.1")
        out[dst + ".a.w"] = out[dst + ".a.w"][:, 0]  # [O, 1, 3, 3, I] -> [O, 3, 3, I]
        out[dst + ".b.w"] = out[dst + ".b.w"][:, :, 0]  # [O, 17, 1, 1, I] -> [O, 17, 1, I]

    def deconv3(dst: str, src: str, norm: str) -> None:  # [Cin, Cout, k, k, k], the batch norm on Cout
        s, t = bn(norm)
        put(dst + ".w", sd[src + ".weight"] * s.reshape(1, -1, 1, 1, 1))
        put(dst + ".b", t)

    def dw(dst: str, src: str) -> None:  # depthwise: `[kh, kw, C]` (the shared depthwise kernel's layout)
        put(dst + ".w", sd[src + ".weight"][:, 0].transpose(1, 2, 0))
        put(dst + ".b", sd[src + ".bias"])

    def linear(dst: str, src: str) -> None:
        put(dst + ".w", sd[src + ".weight"].T)
        put(dst + ".b", sd[src + ".bias"])

    def ln(dst: str, src: str) -> None:
        put(dst + ".w", sd[src + ".weight"])
        put(dst + ".b", sd[src + ".bias"])

    def res(dst: str, src: str, norm: str | None) -> None:  # ResidualBlock (batch norm folded or instance norm kept)
        for i in (1, 2):
            conv(f"{dst}.c{i}", f"{src}.conv{i}", f"{src}.norm{i}" if norm == "batch" else None)
        if src + ".downsample.0.weight" in sd:
            # `norm3` is `downsample.1`; the checkpoint's two copies differ and torch loads `downsample.1` last
            conv(dst + ".down", src + ".downsample.0", src + ".downsample.1" if norm == "batch" else None)

    def res3(dst: str, src: str) -> None:  # ResnetBasicBlock(3D): batch norm folded, no bias
        conv(dst + ".c1", src + ".conv1", src + ".bn1")
        conv(dst + ".c2", src + ".conv2", src + ".bn2")

    def att(dst: str, src: str) -> None:  # FeatureAtt
        conv(dst + ".a", src + ".feat_att.0.conv", src + ".feat_att.0.bn")
        conv(dst + ".b", src + ".feat_att.1")

    # EdgeNeXt-small
    f = "feature."
    conv("edge.stem", f + "stem.0")
    ln("edge.stem_ln", f + "stem.1")
    for s in range(4):
        st = f"{f}stages.{s}."
        if s:
            ln(f"edge.{s}.down_ln", st + "downsample.0")
            conv(f"edge.{s}.down", st + "downsample.1")
        for i in range(EDGE_DEPTHS[s]):
            b, k = f"{st}blocks.{i}.", f"edge.{s}.{i}."
            for n in ("norm", "mlp.fc1", "mlp.fc2"):
                (ln if n == "norm" else linear)(k + n, b + n)
            put(k + "gamma", sd[b + "gamma"])
            if b + "conv_dw.weight" in sd:
                dw(k + "dw", b + "conv_dw")
                continue
            for j in range(EDGE_SCALES[s] - 1):
                dw(f"{k}convs{j}", f"{b}convs.{j}")
            ln(k + "norm_xca", b + "norm_xca")
            put(k + "gamma_xca", sd[b + "gamma_xca"])
            put(k + "temp", sd[b + "xca.temperature"].reshape(1, -1, 1, 1))
            linear(k + "qkv", b + "xca.qkv")
            linear(k + "proj", b + "xca.proj")
            if b + "pos_embd.token_projection.weight" in sd:
                put(k + "pos.w", sd[b + "pos_embd.token_projection.weight"][:, :, 0, 0].T)
                put(k + "pos.b", sd[b + "pos_embd.token_projection.bias"])
    for name in ("deconv32_16", "deconv16_8", "deconv8_4"):
        conv(f"dec.{name}.up", f"{f}{name}.conv1.conv", layout=DECONV)
        for i in (1, 2):
            conv(f"dec.{name}.c{i}", f"{f}{name}.conv2.conv{i}")
    conv("conv4.0", f + "conv4.0.conv")
    res("conv4.1", f + "conv4.1", "instance")
    res("conv4.2", f + "conv4.2", "instance")

    # stems, volume
    conv("stem2.0", "stem_2.0.conv")
    conv("stem2.1", "stem_2.1")
    w0, b0 = sd["corr_stem.0.weight"][:, :, 0, 0, 0], sd["corr_stem.0.bias"]  # [C, 8 + 12 + 12]
    wp, bp = sd["proj_cmb.weight"][:, :, 0, 0], sd["proj_cmb.bias"]  # [12, F]
    n = wp.shape[0]
    wl, wr = w0[:, GROUPS : GROUPS + n], w0[:, GROUPS + n :]
    put("vol.gwc", w0[:, :GROUPS].T * (wp.shape[1] // GROUPS))  # `gwc_volume` averages, upstream sums
    put("vol.left.w", (wl @ wp).T)
    put("vol.left.b", wl @ bp + b0)
    put("vol.right.w", (wr @ wp).T)
    put("vol.right.b", wr @ bp)
    conv("stem3.0", "corr_stem.1.conv", "corr_stem.1.bn")
    res3("stem3.1", "corr_stem.2")
    res3("stem3.2", "corr_stem.3")
    att("vol.att", "corr_feature_att")

    # hourglass
    h = "cost_agg."
    for i in (1, 2, 3):
        conv(f"hg.conv{i}", f"{h}conv{i}.0.conv", f"{h}conv{i}.0.bn")
        reduced(f"hg.conv{i}r", f"{h}conv{i}.1")
    for i in (1, 2, 3):
        deconv3(f"hg.up{i}", f"{h}conv{i}_up.conv", f"{h}conv{i}_up.bn")
    for i in (0, 1):
        conv(f"hg.agg{i}", f"{h}agg_{i}.0.conv", f"{h}agg_{i}.0.bn")
        reduced(f"hg.agg{i}r1", f"{h}agg_{i}.1")
        reduced(f"hg.agg{i}r2", f"{h}agg_{i}.2")
    for name in ("8", "16", "32", "up_16", "up_8"):
        att(f"hg.att{name}", f"{h}feature_att_{name}")
    reduced("hg.out1", h + "conv_out.0")
    reduced("hg.out2", h + "conv_out.1")
    s, t = bn(h + "conv_patch.1")
    wpatch = sd[h + "conv_patch.0.weight"][:, 0] * s[:, None, None, None]  # [C, 4, 4, 4]
    put("hg.patch.w", wpatch.reshape(wpatch.shape[0], -1).T)  # [(kd, kh, kw), C]
    put("hg.patch.b", sd[h + "conv_patch.0.bias"] * s + t)
    for i in range(4):
        a, k = f"{h}atts.4.sa.{i}.", f"hg.sa{i}."
        q, kk, v = (sd[f"{a}self_attn.{n}_proj.weight"] for n in "qkv")
        put(k + "qkv.w", np.concatenate([q, kk, v]).T)
        put(k + "qkv.b", np.concatenate([sd[f"{a}self_attn.{n}_proj.bias"] for n in "qkv"]))
        linear(k + "out", a + "self_attn.out_proj")
        linear(k + "l1", a + "linear1")
        linear(k + "l2", a + "linear2")
        ln(k + "n1", a + "norm1")
        ln(k + "n2", a + "norm2")
    put("pe.table", positions(max_disp // 16, wpatch.shape[0]))

    conv("cls.0", "classifier.0.conv", "classifier.0.bn")
    res3("cls.1", "classifier.1")
    conv("cls.2", "classifier.2")

    # context network
    conv("cnet.conv1", "cnet.conv1", "cnet.norm1")
    for i in range(1, 6):
        for j in (0, 1):
            res(f"cnet.l{i}.{j}", f"cnet.layer{i}.{j}", "batch")
    conv("cnet.conv2", "cnet.conv2.conv", "cnet.conv2.bn")
    for lv in ("04", "08"):
        for j in (0, 1):
            res(f"cnet.o{lv}.{j}.res", f"cnet.outputs{lv}.{j}.0", "batch")
            conv(f"cnet.o{lv}.{j}.conv", f"cnet.outputs{lv}.{j}.1")
    for j in (0, 1):
        conv(f"cnet.o16.{j}.conv", f"cnet.outputs16.{j}")
    put("cam.fc0", sd["cam.fc.0.weight"][:, :, 0, 0].T)
    put("cam.fc2", sd["cam.fc.2.weight"][:, :, 0, 0].T)
    sd["sam.samconv.bias"] = np.zeros(1)
    conv("sam", "sam.samconv")

    # update block
    u = "update_block."
    for g in ("gru16", "gru08", "gru04"):
        conv(f"{g}.conv0", f"{u}{g}.conv0.0")
        conv(f"{g}.conv1", f"{u}{g}.conv1.0")
        for size in ("small", "large"):
            src = f"{u}{g}.{size}_gru."
            sd[src + "zr.weight"] = np.concatenate([sd[src + "convz.weight"], sd[src + "convr.weight"]])
            sd[src + "zr.bias"] = np.concatenate([sd[src + "convz.bias"], sd[src + "convr.bias"]])
            conv(f"{g}.{size}.zr", src + "zr")
            conv(f"{g}.{size}.q", src + "convq")
    for n in ("convc1", "convc2", "convd1", "convd2", "conv"):
        conv(f"enc.{n}", f"{u}encoder.{n}")
    conv("head.0", u + "disp_head.conv.0")
    for i in (2, 3):
        b = f"{u}disp_head.conv.{i}."
        dw(f"head.{i}.dw", b + "dwconv")
        linear(f"head.{i}.pw1", b + "pwconv1")
        linear(f"head.{i}.pw2", b + "pwconv2")
        put(f"head.{i}.gamma", sd[b + "gamma"])
    conv("head.4", u + "disp_head.conv.4")
    conv("mask.0", u + "mask.0")
    conv("mask.2", u + "mask.2")
    conv("spx2.up", "spx_2_gru.conv1.conv", layout=DECONV)
    conv("spx2.conv", "spx_2_gru.conv2.conv")
    conv("spx", "spx_gru.0", layout=DECONV)
    return out


# ------------------------------------------------------------------------------------------------ blocks
P = dict[str, mx.array]
F32 = mx.float32
LN_EPS = 1e-6  # EdgeNeXt's layer norms
SA_EPS = 1e-5  # the disparity transformer's
STRIP_MB = 256  # full-resolution volume rows per strip: about this many MB of a 28-channel volume
VOLUME_MB = 40  # strips of the long full-resolution chains (`volume`, hourglass tail, classifier): ~13 live
SEQ_CHUNK = 1 << 11  # disparity-transformer sequences per evaluated chunk (TAO: 2048 x 4 x 104^2 fp32 scores ~ 350 MB)


def apply(p: P, k: str, x: mx.array, stride: int = 1, padding: int | tuple[int, ...] | None = None) -> mx.array:
    """A 2-D or 3-D convolution with its bias ('same' padding unless given).

    2-D outputs of a ragged width (28) are computed padded to a multiple of 16 and cut: MLX's implicit GEMM is about
    twice as fast on them (full-resolution volume, float16: (17, 1) 64 -> 34 ms, 3x3 44 -> 19 ms; 3x3x3 unchanged).
    """
    w = p[k + ".w"]
    pad = tuple(n // 2 for n in w.shape[1:-1]) if padding is None else padding
    if w.ndim == 5:  # noqa: PLR2004
        return mx.conv3d(x, w, stride=stride, padding=pad) + p[k + ".b"]
    if (
        w.shape[-1] > x.shape[-1]
    ):  # weights zero-padded to a multiple of 16 input channels (ragged ones are 1.5x slower)
        x = mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, w.shape[-1] - x.shape[-1])])
    co = w.shape[0]
    if co >= 16 and co % 16:  # noqa: PLR2004
        w = mx.pad(w, [(0, -co % 16), (0, 0), (0, 0), (0, 0)])
        return mx.conv2d(x, w, stride=stride, padding=pad)[..., :co] + p[k + ".b"]
    return mx.conv2d(x, w, stride=stride, padding=pad) + p[k + ".b"]


def _apply_wide(p: P, k: str, x: mx.array) -> mx.array:
    """`apply` on a map with the unnormalised ViT features in it: float32, saturated to `x`'s dtype's finite range.

    MLX's float16 Winograd overflows in its transforms on inputs in the hundreds, and its NaNs spread over the whole
    disparity map (`foundationstereo-vit-l` at 1024x1536). Both callers run once per pair.
    """
    if x.dtype == mx.float32:
        return apply(p, k, x)
    y = apply({n: p[n].astype(mx.float32) for n in (k + ".w", k + ".b")}, k, x.astype(mx.float32))
    top = mx.finfo(x.dtype).max
    return mx.clip(y, -top, top).astype(x.dtype)


def _dw(p: P, k: str, x: mx.array) -> mx.array:
    """A depthwise convolution, 'same' padding (`[kh, kw, C]` weight)."""
    w, b = p[k + ".w"], p[k + ".b"]
    pad, c = w.shape[0] // 2, w.shape[-1]
    if c % 4 == 0:
        return depthwise(x, w, b, (1, 1), (pad, pad), (1, 1))
    return mx.conv2d(x, w.transpose(2, 0, 1)[..., None], padding=pad, groups=c) + b


def _ln(p: P, k: str, x: mx.array, eps: float = LN_EPS) -> mx.array:
    return auto_layer_norm(x, p[k + ".w"], p[k + ".b"], eps)


def lin(p: P, k: str, x: mx.array) -> mx.array:
    """Linear layer `k`."""
    return x @ p[k + ".w"] + p[k + ".b"]


def _gelu(x: mx.array) -> mx.array:
    """`nn.GELU()` (exact)."""
    return x * (1 + mx.erf(x * SQRT1_2)) * 0.5


def _normalize(x: mx.array, axis: int) -> mx.array:
    """`F.normalize` in float32."""
    x = x.astype(F32)
    return x / mx.maximum(mx.sqrt(mx.square(x).sum(axis=axis, keepdims=True)), 1e-12)


def fourier(h: int, w: int, hidden: int = 32) -> np.ndarray:
    """EdgeNeXt's `PositionalEncodingFourier` features `[h * w, 2 * hidden]` (float32, before the projection)."""
    y = np.broadcast_to(np.arange(1, h + 1, dtype=np.float32)[:, None], (h, w))
    x = np.broadcast_to(np.arange(1, w + 1, dtype=np.float32)[None], (h, w))
    scale = np.float32(2 * math.pi)
    y, x = y / (np.float32(h) + np.float32(1e-6)) * scale, x / (np.float32(w) + np.float32(1e-6)) * scale
    dim_t = np.float32(1e4) ** (2 * np.floor(np.arange(hidden, dtype=np.float32) / 2) / np.float32(hidden))

    def enc(v: np.ndarray) -> np.ndarray:
        v = v[..., None] / dim_t
        return np.stack([np.sin(v[..., 0::2]), np.cos(v[..., 1::2])], -1).reshape(h, w, hidden)

    return np.ascontiguousarray(np.concatenate([enc(y), enc(x)], -1).reshape(h * w, 2 * hidden), dtype=np.float32)


# ------------------------------------------------------------------------------------------------ features
def _conv_block(p: P, k: str, x: mx.array) -> mx.array:
    y = _ln(p, k + "norm", _dw(p, k + "dw", x))
    return x + p[k + "gamma"] * lin(p, k + "mlp.fc2", _gelu(lin(p, k + "mlp.fc1", y)))


def _xca(p: P, k: str, t: mx.array) -> mx.array:
    """`CrossCovarianceAttn`: channel attention per head (float32 norms, scores and softmax)."""
    b, n, c = t.shape
    qkv = lin(p, k + "qkv", t).reshape(b, n, 3, EDGE_HEADS, c // EDGE_HEADS).transpose(2, 0, 3, 4, 1)
    q, kk, v = _normalize(qkv[0], -1), _normalize(qkv[1], -1), qkv[2]
    attn = mx.softmax((q @ kk.swapaxes(-1, -2)) * p[k + "temp"].astype(F32), axis=-1).astype(t.dtype)
    return lin(p, k + "proj", (attn @ v).transpose(0, 3, 1, 2).reshape(b, n, c))


def _split_block(p: P, k: str, x: mx.array, scales: int, pos: mx.array | None) -> mx.array:
    """`SplitTransposeBlock`."""
    b, h, w, c = x.shape
    width = -(-c // scales)
    spx = [x[..., i * width : min(c, (i + 1) * width)] for i in range(scales)]
    outs, sp = [], spx[0]
    for j in range(scales - 1):
        sp = _dw(p, f"{k}convs{j}", sp if j == 0 else sp + spx[j])
        outs.append(sp)
    t = mx.concatenate([*outs, spx[-1]], axis=-1).reshape(b, h * w, c)
    if pos is not None:
        t = t + lin(p, k + "pos", pos)
    t = t + p[k + "gamma_xca"] * _xca(p, k, _ln(p, k + "norm_xca", t))
    y = lin(p, k + "mlp.fc2", _gelu(lin(p, k + "mlp.fc1", _ln(p, k + "norm", t))))
    return x + (p[k + "gamma"] * y).reshape(b, h, w, c)


def edgenext(p: P, x: mx.array) -> list[mx.array]:
    """EdgeNeXt-small stages of `[B, H, W, 3]` -> `[x4, x8, x16, x32]`."""
    x = _ln(p, "edge.stem_ln", apply(p, "edge.stem", x, stride=4, padding=0))
    outs = []
    for s in range(4):
        if s:
            x = apply(p, f"edge.{s}.down", _ln(p, f"edge.{s}.down_ln", x), stride=2, padding=0)
        for i in range(EDGE_DEPTHS[s]):
            k = f"edge.{s}.{i}."
            if k + "qkv.w" in p:
                pos = mx.array(fourier(*x.shape[1:3])).astype(x.dtype) if k + "pos.w" in p else None
                x = _split_block(p, k, x, EDGE_SCALES[s], pos)
            else:
                x = _conv_block(p, k, x)
        outs.append(x)
    return outs


def _res_in(p: P, k: str, x: mx.array) -> mx.array:
    """`ResidualBlock(norm_fn="instance")` without downsampling."""
    y = relu(inorm(apply(p, k + ".c1", x)))
    return relu(x + relu(inorm(apply(p, k + ".c2", y))))


def _up_in(p: P, k: str, x: mx.array, rem: mx.array) -> mx.array:
    """`Conv2x_IN(deconv=True, concat=True)`."""
    y = leaky(inorm(mx.conv_transpose2d(x, p[k + ".up.w"], stride=2, padding=1) + p[k + ".up.b"]))
    y = mx.concatenate([y, rem], axis=-1)
    t = inorm(apply(p, k + ".c2", relu(inorm(apply(p, k + ".c1", y)))))
    return relu(y + t)


def decoder(p: P, xs: list[mx.array], vit: mx.array) -> list[mx.array]:
    """`Feature`'s U-Net decoder: `[x4, x8, x16, x32]` + the ViT map -> the matching features."""
    x4, x8, x16, x32 = xs
    x16 = _up_in(p, "dec.deconv32_16", x32, x16)
    x8 = _up_in(p, "dec.deconv16_8", x16, x8)
    x4 = _up_in(p, "dec.deconv8_4", x8, x4)
    x4 = leaky(inorm(_apply_wide(p, "conv4.0", mx.concatenate([x4, vit.astype(x4.dtype)], axis=-1))))
    return [_res_in(p, "conv4.2", _res_in(p, "conv4.1", x4)), x8, x16, x32]


# ------------------------------------------------------------------------------------------------ volumes
def res3(p: P, k: str, x: mx.array) -> mx.array:
    """`ResnetBasicBlock3D` (batch norms folded)."""
    return relu(x + apply(p, k + ".c2", relu(apply(p, k + ".c1", x))))


def gate(p: P, k: str, feat: mx.array, *, inst: bool = False) -> mx.array:
    """`FeatureAtt`'s sigmoid gate of the image features (`inst`: its inner instance norm, TAO's variant)."""
    a = apply(p, k + ".a", feat)
    return mx.sigmoid(apply(p, k + ".b", leaky(inorm(a) if inst else a)))[:, None]


def _att(p: P, k: str, cv: mx.array, feat: mx.array, *, inst: bool = False) -> mx.array:
    """`FeatureAtt`: the volume times a sigmoid gate of the image features."""
    return cv * gate(p, k, feat, inst=inst)


def _reduced(p: P, k: str, x: mx.array) -> mx.array:
    """`Conv3dNormActReduced`: (1, 3, 3) then (17, 1, 1), each + ReLU, as 2-D convolutions."""
    b, d, h, w, c = x.shape
    y = relu(apply(p, k + ".a", x.reshape(b * d, h, w, c)))
    o = y.shape[-1]
    return relu(apply(p, k + ".b", y.reshape(b, d, h * w, o))).reshape(b, d, h, w, o)


def stem_volume(p: P, gl: mx.array, gr: mx.array, left: mx.array, right: mx.array, depth: int) -> mx.array:  # noqa: PLR0913, PLR0917
    """`corr_stem` of the gwc + concat volume of one row strip (before `corr_feature_att`).

    `gl`, `gr`: group-normalised float32 features; `left`, `right`: the folded 1x1x1 convolution's per-pixel terms.
    """
    w = gl.shape[2]
    v = gwc_volume(gl, gr, depth, GROUPS).astype(left.dtype) @ p["vol.gwc"]
    rp = mx.pad(right, [(0, 0), (0, 0), (depth - 1, 0), (0, 0)])
    shifted = mx.stack([rp[:, :, depth - 1 - d : depth - 1 - d + w] for d in range(depth)], axis=1)
    v = leaky(apply(p, "stem3.0", v + left[:, None] + shifted))
    return res3(p, "stem3.2", res3(p, "stem3.1", v))


def patch_conv(p: P, x: mx.array) -> mx.array:
    """`conv_patch`: depthwise 4x4x4, stride 4 (+ folded batch norm), float32 sums."""
    b, d, h, w, c = x.shape
    t = x.reshape(b, d // 4, 4, h // 4, 4, w // 4, 4, c).astype(F32)
    k = p["hg.patch.w"].astype(F32).reshape(1, 1, 4, 1, 4, 1, 4, c)
    return ((t * k).sum(axis=(2, 4, 6)) + p["hg.patch.b"]).astype(x.dtype)


def transformer(p: P, x: mx.array, *, standard: bool = False, layers: int = 4) -> mx.array:
    """`CostVolumeDisparityAttention` of `[B, D, H, W, C]`: upstream's SDPA call attends over the 4 heads.

    `standard`: TAO's layout, `[N, D, C]` viewed as `[N, 4, D, C / 4]` (a reinterpretation, attention along D).
    """
    b, d, h, w, c = x.shape
    t = x.transpose(0, 2, 3, 1, 4).reshape(b * h * w, d, c) + p["pe.table"][:d].astype(x.dtype)
    if t.shape[0] > SEQ_CHUNK:  # the sequences are independent: chunks through all layers, each evaluated
        outs = []
        for a in range(0, t.shape[0], SEQ_CHUNK):
            y = _sa_layers(p, t[a : a + SEQ_CHUNK], standard=standard, layers=layers)
            mx.eval(y)
            outs.append(y)
        t = mx.concatenate(outs)
    else:
        t = _sa_layers(p, t, standard=standard, layers=layers)
    return t.reshape(b, h, w, d, c).transpose(0, 3, 1, 2, 4)


def _sa_layers(p: P, t: mx.array, *, standard: bool, layers: int = 4) -> mx.array:
    """The transformer's `layers` layers of `[N, D, C]` sequences (position embedding added)."""
    _, d, c = t.shape
    hd = c // 4
    for i in range(layers):
        k = f"hg.sa{i}."
        qkv = lin(p, k + "qkv", t)
        if standard:
            q, kk, v = (qkv[..., j * c : (j + 1) * c].reshape(t.shape[0], 4, d, hd) for j in range(3))
        else:
            qkv = qkv.reshape(t.shape[0], d, 3, 4, hd)
            q, kk, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        o = attention(q, kk, v, scale=hd**-0.5).reshape(t.shape)
        t = _add_ln(t, lin(p, k + "out", o), p[k + "n1.w"], p[k + "n1.b"])
        t = _add_ln(t, lin(p, k + "l2", _gelu(lin(p, k + "l1", t))), p[k + "n2.w"], p[k + "n2.b"])
    return t


@mx.compile
def _add_ln(x: mx.array, y: mx.array, w: mx.array, b: mx.array) -> mx.array:
    """`LayerNorm(x + y)` with float32 statistics.

    `mx.fast.layer_norm` is ~20x slower at C = 28 (350 vs 31 ms over 2.4M tokens).
    """
    u = (x + y).astype(F32)
    d = u - u.mean(-1, keepdims=True)
    return (d * mx.rsqrt((d * d).mean(-1, keepdims=True) + SA_EPS)).astype(x.dtype) * w + b


def _up4(x: mx.array, axis: int) -> mx.array:
    """Linear x4 up-sampling along `axis` (align_corners=False, edges clamped): one trilinear axis."""
    n = x.shape[axis]
    first = mx.take(x, mx.array([0]), axis=axis)
    last = mx.take(x, mx.array([n - 1]), axis=axis)
    prev = mx.concatenate([first, mx.take(x, mx.arange(n - 1), axis=axis)], axis=axis)
    nxt = mx.concatenate([mx.take(x, mx.arange(1, n), axis=axis), last], axis=axis)
    phases = [0.375 * prev + 0.625 * x, 0.125 * prev + 0.875 * x, 0.875 * x + 0.125 * nxt, 0.625 * x + 0.375 * nxt]
    y = mx.stack(phases, axis=axis + 1)
    shape = list(x.shape)
    shape[axis] *= 4
    return y.reshape(shape)


def hourglass_mid(p: P, c1: mx.array, f8: mx.array, f16: mx.array, f32: mx.array, *, inst: bool = False) -> mx.array:  # noqa: PLR0913
    """The hourglass from its first stride-2 convolution's output to `feature_att_up_8` (1/2 .. 1/8 volumes)."""
    conv1 = _att(p, "hg.att8", _reduced(p, "hg.conv1r", c1), f8, inst=inst)
    conv2 = _att(p, "hg.att16", _reduced(p, "hg.conv2r", leaky(apply(p, "hg.conv2", conv1, stride=2))), f16, inst=inst)
    conv3 = _att(p, "hg.att32", _reduced(p, "hg.conv3r", leaky(apply(p, "hg.conv3", conv2, stride=2))), f32, inst=inst)
    up = leaky(deconv(conv3, (p["hg.up3.w"], p["hg.up3.b"], 2, 1)))
    conv2 = leaky(apply(p, "hg.agg0", mx.concatenate([up, conv2], axis=-1)))
    conv2 = _att(p, "hg.attup_16", _reduced(p, "hg.agg0r2", _reduced(p, "hg.agg0r1", conv2)), f16, inst=inst)
    up = leaky(deconv(conv2, (p["hg.up2.w"], p["hg.up2.b"], 2, 1)))
    conv1 = leaky(apply(p, "hg.agg1", mx.concatenate([up, conv1], axis=-1)))
    return _att(p, "hg.attup_8", _reduced(p, "hg.agg1r2", _reduced(p, "hg.agg1r1", conv1)), f8, inst=inst)


def hourglass_tail(p: P, conv1: mx.array, xp: mx.array, r0: int, r1: int, *, standard: bool = False) -> mx.array:  # noqa: PLR0913
    """`conv_out(conv1_up(conv1) + up4(xp))` for the full-resolution rows `[r0, r1)` (only their inputs read).

    `standard`: TAO's order, the disparity transformer on the up-sampled patches (`merge_attention`).
    """
    h8, h16 = conv1.shape[2], xp.shape[2]
    a, b = max(0, r0 // 2 - 1), min(h8, (r1 + 1) // 2 + 1)
    y = leaky(deconv(conv1[:, :, a:b], (p["hg.up1.w"], p["hg.up1.b"], 2, 1)))[:, :, r0 - 2 * a : r1 - 2 * a]
    a, b = max(0, r0 // 4 - 1), min(h16, (r1 - 1) // 4 + 2)
    up = _up4(_up4(_up4(xp[:, :, a:b], 1), 2), 3)[:, :, r0 - 4 * a : r1 - 4 * a]
    if standard:
        up = transformer(p, up, standard=True)
    return _reduced(p, "hg.out2", _reduced(p, "hg.out1", y + up))


def logits(p: P, x: mx.array, key: str = "cls.2") -> mx.array:
    """`classifier`'s last convolution `key` (one output) of `[1, D, h, W, C]`: float32 `[1, D, h, W]`.

    One 2-D convolution of the D slices with an output per depth tap, the taps summed shifted along D (float32):
    `mx.conv3d` with one output is ~10x slower (104x128x184, 14 channels: 344 -> 30 ms).
    """
    _, d, h, wd, c = x.shape
    w = p[key + ".w"]  # [1, kd, kh, kw, C]
    kd, kh, kw = w.shape[1:4]
    y = mx.conv2d(x.reshape(d, h, wd, c), w[0], padding=(kh // 2, kw // 2)).astype(F32)  # [D, h, W, kd]
    pd = kd // 2
    y = mx.pad(y, [(pd, pd), (0, 0), (0, 0), (0, 0)])
    out = y[0:d, :, :, 0]
    for a in range(1, kd):
        out = out + y[a : a + d, :, :, a]
    return (out + p[key + ".b"].astype(F32))[None]


def classify(p: P, comb: mx.array) -> mx.array:
    """`classifier` + softmax over disparities + regression: `[1, D, h, W, C]` -> float32 `[1, h, W, 1]`."""
    y = res3(p, "cls.1", leaky(apply(p, "cls.0", comb)))
    c = logits(p, y)  # [1, D, h, W]
    prob = mx.softmax(c, axis=1)
    dv = mx.arange(c.shape[1], dtype=F32).reshape(1, -1, 1, 1)
    return (prob * dv).sum(axis=1)[..., None]


# ------------------------------------------------------------------------------------------------ context, update
def _res_bn(p: P, k: str, x: mx.array, stride: int) -> mx.array:
    """`ResidualBlock(norm_fn="batch")` (folded)."""
    y = relu(apply(p, k + ".c2", relu(apply(p, k + ".c1", x, stride=stride))))
    if k + ".down.w" in p:
        x = apply(p, k + ".down", x, stride=stride, padding=0)
    return relu(x + y)


def _layer(p: P, k: str, x: mx.array, stride: int) -> mx.array:
    return _res_bn(p, k + ".1", _res_bn(p, k + ".0", x, stride), 1)


def context(
    p: P, x: mx.array, vit: mx.array, *, inst: bool = False
) -> tuple[list[mx.array], list[mx.array], list[mx.array]]:
    """`ContextNetDino` + tanh / relu, `cam` and `sam`: the GRU states, inputs and attention maps (1/4, 1/8, 1/16).

    `inst`: `conv2`'s norm is an instance norm (TAO), not a folded batch norm.
    """
    x = relu(apply(p, "cnet.conv1", x))
    x = _layer(p, "cnet.l3", _layer(p, "cnet.l2", _layer(p, "cnet.l1", x, 1), 2), 2)
    x = _apply_wide(p, "cnet.conv2", mx.concatenate([x, vit.astype(x.dtype)], axis=-1))
    x = leaky(inorm(x) if inst else x)
    y = _layer(p, "cnet.l4", x, 2)
    z = _layer(p, "cnet.l5", y, 2)
    outs = [
        [apply(p, f"cnet.o04.{j}.conv", _res_bn(p, f"cnet.o04.{j}.res", x, 1)) for j in (0, 1)],
        [apply(p, f"cnet.o08.{j}.conv", _res_bn(p, f"cnet.o08.{j}.res", y, 1)) for j in (0, 1)],
        [apply(p, f"cnet.o16.{j}.conv", z) for j in (0, 1)],
    ]
    net = [mx.tanh(o[0]) for o in outs]
    inp = [relu(o[1]) for o in outs]

    def fc(v: mx.array) -> mx.array:
        return relu(v @ p["cam.fc0"]) @ p["cam.fc2"]

    def pool(v: mx.array) -> mx.array:  # the mean over float32: a float16 sum of a 1/4 map can overflow
        return v.astype(F32).mean(axis=(1, 2), keepdims=True).astype(v.dtype)

    inp = [mx.sigmoid(fc(pool(v)) + fc(v.max(axis=(1, 2), keepdims=True))) * v for v in inp]
    att = [
        mx.sigmoid(apply(p, "sam", mx.concatenate([v.mean(-1, keepdims=True), v.max(-1, keepdims=True)], -1)))
        for v in inp
    ]
    return net, inp, att


def _sel_gru(p: P, g: str, att: mx.array, h: mx.array, *x: mx.array) -> mx.array:
    """`SelectiveConvGRU`: a 1x1-ish and a large-kernel ConvGRU mixed by the attention map."""
    x = relu(apply(p, g + ".conv0", mx.concatenate(x, axis=-1)))
    hx = relu(apply(p, g + ".conv1", mx.concatenate([x, h], axis=-1)))
    k = h.shape[-1]
    out = []
    for size in ("small", "large"):
        zr = mx.sigmoid(apply(p, f"{g}.{size}.zr", hx))
        z, r = zr[..., :k], zr[..., k:]
        q = mx.tanh(apply(p, f"{g}.{size}.q", mx.concatenate([r * h, x], axis=-1)))
        out.append(h + z * (q - h))
    hs, hl = out
    return hl + att * (hs - hl)


def _edge_conv(p: P, k: str, x: mx.array) -> mx.array:
    """`EdgeNextConvEncoder(norm=None)`."""
    return x + p[k + ".gamma"] * lin(p, k + ".pw2", _gelu(lin(p, k + ".pw1", _dw(p, k + ".dw", x))))


def update_coarse(  # noqa: PLR0913, PLR0917 - the update block's inputs
    p: P, net: list[mx.array], inp: list[mx.array], att: list[mx.array], corr: mx.array, disp: mx.array
) -> list[mx.array]:
    """`update_fast` up to its 1/4 GRU: `[n1, n2, gru04's input]`; `disp` float32 `[1, H, W, 1]`."""
    n0, n1, n2 = net
    n2 = _sel_gru(p, "gru16", att[2], n2, inp[2], pool2x(n1))
    n1 = _sel_gru(p, "gru08", att[1], n1, inp[1], pool2x(n0), interp(n2, n1.shape[1:3]))
    d16 = disp.astype(n0.dtype)
    cor = relu(apply(p, "enc.convc2", relu(apply(p, "enc.convc1", corr.astype(n0.dtype)))))
    dsp = relu(apply(p, "enc.convd2", relu(apply(p, "enc.convd1", d16))))
    out = relu(apply(p, "enc.conv", mx.concatenate([cor, dsp], axis=-1)))
    return [n1, n2, mx.concatenate([inp[0], out, d16], axis=-1)]


def update_fine(p: P, n0: mx.array, n1: mx.array, att0: mx.array, x: mx.array) -> tuple[mx.array, mx.array]:
    """`update_fast`'s 1/4 GRU and disparity head: `(n0, delta)`."""
    n0 = _sel_gru(p, "gru04", att0, n0, x, interp(n1, n0.shape[1:3]))
    y = relu(apply(p, "head.0", n0))
    y = _edge_conv(p, "head.3", _edge_conv(p, "head.2", y))
    return n0, apply(p, "head.4", y)


def upsample(p: P, disp: mx.array, net0: mx.array, stem2: mx.array, *, tao: bool = False) -> mx.array:
    """`upsample_fast`: float32 `[1, H, W]` from the 1/4 disparity `[1, H/4, W/4, 1]` (`tao`: no `spx2.conv` act)."""
    mask = 0.25 * relu(apply(p, "mask.2", relu(apply(p, "mask.0", net0))))
    x = leaky(mx.conv_transpose2d(mask, p["spx2.up.w"], stride=2, padding=1) + p["spx2.up.b"])
    x = apply(p, "spx2.conv", mx.concatenate([x, stem2], axis=-1))
    x = x if tao else leaky(x)
    spx = mx.softmax((mx.conv_transpose2d(x, p["spx.w"], stride=2, padding=1) + p["spx.b"]).astype(F32), axis=-1)
    return context_upsample(disp[0, ..., 0] * 4.0, spx)


def stem2(p: P, x: mx.array) -> mx.array:
    """`stem_2`: `BasicConv_IN` (stride 2) then convolution, instance norm, ReLU."""
    return relu(inorm(apply(p, "stem2.1", leaky(inorm(apply(p, "stem2.0", x, stride=2))))))


def resize_hw(h: int, w: int, divider: int = 112, most: int = 1344) -> tuple[int, int]:
    """`get_resize_keep_aspect_ratio(h, w, divider, most, most)`: the DINOv2 input size."""

    def up(v: float) -> int:
        return math.ceil(v / divider) * divider

    hr, wr = up(h), up(w)
    if max(hr, wr) > most:
        if hr > wr:
            hr, wr = most, up(wr * most / hr)
        else:
            hr, wr = up(hr * most / wr), most
    return hr, wr


def strips(n: int, rows: int, *, even: bool = False) -> list[tuple[int, int]]:
    """`[start, end)` row strips of `rows` covering `n` (`even`: as many, of equal height)."""
    if even:
        rows = -(-n // -(-n // rows))
    return [(a, min(n, a + rows)) for a in range(0, n, rows)]


def gnorm(x: mx.array) -> mx.array:
    """Group-wise `F.normalize` (float32) of `[1, H, W, F]` for the correlation volume."""
    b, h, w, c = x.shape
    return _normalize(x.reshape(b, h, w, GROUPS, c // GROUPS), -1).reshape(b, h, w, c)


class Engine:
    """The MLX network of one loaded model: converted weights, the DINOv2 position tables and the forward pieces."""

    tao = False  # NVIDIA TAO's variant (`c_foundationstereo`): instance norms, the transformer after the up-sampling

    def __init__(self, p: P, encoder: str, iters: int, max_disp: int, dtype: str) -> None:
        """`p`: `prepare`'s arrays in the run dtype (`fp32` ones float32)."""
        self.dtype = getattr(mx, dtype)
        self.cls, self.pos, self.bias = (np.array(p.pop(k)) for k in HOST)
        self.p = p
        self.dino = {k.removeprefix("dino."): v for k, v in p.items() if k.startswith("dino.")}
        self.encoder, self.iters, self.depth = encoder, iters, max_disp // 4
        mx.eval(p)
        wrap = mx.compile if tuning().compile_steps else (lambda f: f)
        self._dino, self._head, self._cnn = wrap(self.dino_layers), wrap(self.head), wrap(self.cnn)
        self._coarse, self._fine = wrap(self.coarse), wrap(self.fine)
        self.tables: dict[tuple[int, int], mx.array] = {}

    def table(self, h0: int, w0: int) -> mx.array:
        """The DINOv2 embedding table of an `h0 x w0` patch grid in the run dtype (the last one kept)."""
        if (h0, w0) not in self.tables:
            self.tables = {(h0, w0): mx.array(dinov2_table(self.cls, self.pos, self.bias, h0, w0)).astype(self.dtype)}
        return self.tables[h0, w0]

    def rows(self, w: int, mb: int | None = None) -> int:
        """Rows of a full-resolution volume strip of about `mb` (default `STRIP_MB`) MB."""
        return max(8, (mb or STRIP_MB) * 2**20 // (28 * self.depth * w * self.dtype.size))

    # ---------------------------------------------------------------------------------------------- stages
    def features(self, x: mx.array, table: mx.array) -> list[mx.array]:
        """Normalised float32 `[2, 3, H, W]` (left, right) -> `[x4, x8, x16, x32]` of both, left ViT map, `stem_2`.

        Evaluated in pieces: the DINOv2 layers, the DPT head image by image (at batch 2 its full-resolution end is
        ViT-L's peak: 2.1 GB at 512 x 736 against 1.0 GB, at the same speed), then the CNN features.
        """
        feats = self._dino(x, table)
        mx.eval(feats)
        vit = []
        for i in range(x.shape[0]):
            vit.append(self._head([t[i : i + 1] for t in feats], x.shape[2:]))
            mx.eval(vit[-1])
        del feats
        return self._cnn(x, mx.concatenate(vit))

    def dino_layers(self, x: mx.array, table: mx.array) -> list[mx.array]:
        """The DINOv2 patch tokens of `dav2.LAYERS` (`[B, N, K]`, run dtype) of normalised float32 `[B, 3, H, W]`."""
        hr, wr = resize_hw(*x.shape[2:])
        xin = bicubic(x, (hr, wr)).astype(self.dtype)
        enc = self.encoder
        return [t[:, 1:] for t in dinov2_layers(self.dino, dav2.HEADS[enc], xin, table, dav2.LAYERS[enc])]

    def head(self, feats: list[mx.array], size: tuple[int, int]) -> mx.array:
        """`dino_layers`' tokens -> the ViT feature map `[B, H / 4, W / 4, F / 2]` of `size = (H, W)` images."""
        h, w = size
        hr, wr = resize_hw(h, w)
        return interp(dav2.head_features(self.dino, feats, hr // 14, wr // 14), (h // 4, w // 4))

    def cnn(self, x: mx.array, vit: mx.array) -> list[mx.array]:
        """`[x4, x8, x16, x32]` of both images, the left ViT map and `stem_2` from `x` and both ViT maps."""
        p = self.p
        xh = x.transpose(0, 2, 3, 1).astype(self.dtype)
        fs = decoder(p, edgenext(p, xh), vit)
        return [*fs, vit[:1], stem2(p, xh[:1])]

    def volume(self, fl: mx.array, fr: mx.array) -> mx.array:
        """`corr_feature_att(corr_stem(volume))`: `[1, D, H, W, 28]`, row strip by row strip (halo 5)."""
        p, depth = self.p, self.depth
        gl, gr = gnorm(fl), gnorm(fr)
        left, right = lin(p, "vol.left", fl), lin(p, "vol.right", fr)
        h, w = fl.shape[1:3]
        g = gate(p, "vol.att", fl)
        outs = []
        for h0, h1 in strips(h, self.rows(w, VOLUME_MB), even=True):
            a, b = max(0, h0 - 5), min(h, h1 + 5)
            v = stem_volume(p, gl[:, a:b], gr[:, a:b], left[:, a:b], right[:, a:b], depth)[:, :, h0 - a : h1 - a]
            v = v * g[:, :, h0:h1]
            mx.eval(v)
            outs.append(v)
        return mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]

    def hourglass(self, x: mx.array, fl: list[mx.array]) -> mx.array:
        """`hourglass_fast`: the full-resolution head and tail in row strips."""
        p = self.p
        _, _, h, w, _ = x.shape
        rows = self.rows(w)
        orows = max(4, rows // 2)
        c1 = []
        for o0, o1 in strips(h // 2, orows):
            a, b = max(0, 2 * o0 - 2), min(h, 2 * o1 + 2)
            y = leaky(apply(p, "hg.conv1", x[:, :, a:b], stride=2))[:, :, o0 - a // 2 : o1 - a // 2]
            mx.eval(y)
            c1.append(y)
        c1 = mx.concatenate(c1, axis=2) if len(c1) > 1 else c1[0]
        xp = self.patches(x, max(4, rows // 4 * 4))
        del x
        conv1 = hourglass_mid(p, c1, fl[1], fl[2], fl[3], inst=self.tao)
        if not self.tao:
            xp = transformer(p, xp)
        mx.eval(conv1, xp)
        outs = []
        for h0, h1 in strips(h, self.rows(w, VOLUME_MB), even=True):
            r0, r1 = max(0, h0 - 2), min(h, h1 + 2)
            y = hourglass_tail(p, conv1, xp, r0, r1, standard=self.tao)[:, :, h0 - r0 : h1 - r0]
            mx.eval(y)
            outs.append(y)
        return mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]

    def patches(self, x: mx.array, rows: int) -> mx.array:
        """`conv_patch` of the volume, `rows` input rows at a time."""
        xp = []
        for a, b in strips(x.shape[2], rows):
            y = patch_conv(self.p, x[:, :, a:b])
            mx.eval(y)
            xp.append(y)
        return mx.concatenate(xp, axis=2) if len(xp) > 1 else xp[0]

    def init_disp(self, comb: mx.array) -> mx.array:
        """`classifier_strips`: float32 `[1, H, W, 1]` (halo 6)."""
        _, _, h, w, _ = comb.shape
        outs = []
        for h0, h1 in strips(h, self.rows(w, VOLUME_MB), even=True):
            a, b = max(0, h0 - 6), min(h, h1 + 6)
            y = classify(self.p, comb[:, :, a:b])[:, h0 - a : h1 - a]
            mx.eval(y)
            outs.append(y)
        return mx.concatenate(outs, axis=1) if len(outs) > 1 else outs[0]

    def coarse(self, net: list[mx.array], ctx: list[mx.array], disp: mx.array, state: list[mx.array]) -> list[mx.array]:
        """A GRU iteration's lookup, 1/16 and 1/8 GRUs and motion encoder: `update_coarse`'s `[n1, n2, x]`."""
        return update_coarse(self.p, net, ctx[:3], ctx[3:], GeoLookup.lookup(disp, state), disp)

    def fine(self, n0: mx.array, n1: mx.array, att0: mx.array, x: mx.array, disp: mx.array) -> list[mx.array]:
        """The rest of the iteration: `[n0, disp + delta]`."""
        n0, delta = update_fine(self.p, n0, n1, att0, x)
        return [n0, disp + delta.astype(F32)]

    def step(self, net: list[mx.array], ctx: list[mx.array], disp: mx.array, state: list[mx.array]) -> list[mx.array]:
        """One GRU iteration, `[*net, disp]`, in two evaluated halves (one graph: +20% transient at fp32, same time)."""
        n1, n2, x = self._coarse(net, ctx, disp, state)
        mx.eval(n1, n2, x)
        n0, disp = self._fine(net[0], n1, ctx[3], x, disp)
        return [n0, n1, n2, disp]

    def normalize(self, left: mx.array, right: mx.array) -> mx.array:
        """Both images (0..255) ImageNet-normalised, `[2, 3, H, W]` float32."""
        mean = mx.array(np.array(MEAN, np.float32).reshape(1, 3, 1, 1))
        std = mx.array(np.array(STD, np.float32).reshape(1, 3, 1, 1))
        return (mx.concatenate([left, right]) / 255.0 - mean) / std

    def pair(self, left: mx.array, right: mx.array) -> mx.array:
        """`[1, 3, H, W]` float32 images -> float32 `[1, H, W]` disparity."""
        p, dt = self.p, self.dtype
        x = self.normalize(left, right)
        h, w = x.shape[2:]
        hr, wr = resize_hw(h, w)
        *fs, vit, s2 = self.features(x, self.table(hr // 14, wr // 14))
        mx.eval(fs, vit, s2)
        fl, fr = [f[:1] for f in fs], [f[1:] for f in fs]
        comb = self.hourglass(self.volume(fl[0], fr[0]), fl)
        disp = self.init_disp(comb)
        net, inp, att = context(p, x[:1].transpose(0, 2, 3, 1).astype(dt), vit, inst=self.tao)
        ctx = [*inp, *att]
        mx.eval(net, ctx, disp)
        f1 = _normalize(fl[0], -1).astype(dt)
        f2 = _normalize(fr[0], -1).astype(dt)
        state = GeoLookup(f1, f2, comb, LEVELS, RADIUS, dt, geo_dtype=dt).state()
        del comb, fs, fl, fr, f1, f2
        mx.eval(state)
        for i, a in enumerate(state):  # `linear_sample` would copy the strided pyramids every step (~3x slower)
            state[i] = mx.contiguous(a)
            del a
            mx.eval(state[i])
        for _ in range(self.iters):
            *net, disp = self.step(net, ctx, disp, state)
            mx.eval(net, disp)
        return upsample(p, disp, net[0], s2, tao=self.tao)

    def __call__(self, left: mx.array, right: mx.array) -> mx.array:
        """Batches of `[B, 3, H, W]` float32 images (0..255) -> float32 `[B, H, W]` disparities, pair by pair."""
        outs = []
        for i in range(left.shape[0]):
            d = self.pair(left[i : i + 1], right[i : i + 1])
            mx.eval(d)
            outs.append(d)
        return mx.concatenate(outs) if len(outs) > 1 else outs[0]
