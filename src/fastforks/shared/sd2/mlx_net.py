"""The Stable Diffusion 2 UNet and VAE on Apple MLX, hand-written: NHWC maps, `[B, N, C]` tokens, the run dtype.

The maths of `net.unet.UNet2DConditionModel` and `net.vae.AutoencoderKL` (the SD2 configurations Marigold, Lotus,
DepthFM and StableNormal ship), parametrised by the configuration `prepare` reads off the checkpoint (block widths,
which blocks attend, input / output channels, a class embedding) plus the attention heads the family gives. The
denoising loop, the scheduler and the noise stay with the family (on the host, one evaluated UNet step at a time).

Prepared once, at conversion (numpy float64, stored in the run dtype):
- convolutions as MLX's `[O, kH, kW, I]`, linear layers as `[in, out]` matrices, 1x1 convolutions as matmuls;
- every LayerNorm affine folded into the projection after it (attention q / k / v, the GEGLU projection), each
  transformer's GroupNorm affine into `proj_in`, the VAE attention's GroupNorm affine into its q / k / v; the
  attention scale `1 / sqrt(head dim)` into q; self-attention's q / k / v as one matmul;
- the cross-attention keys and values of the fixed text embedding (`text`, the family's prompt), per transformer;
- the VAE's `quant_conv` folded into the encoder's `conv_out`; the UNet resnets' `conv1` bias joined to their
  time-embedding bias.

At run time: GroupNorm statistics are float32 (per-channel partial sums in one Metal pass, combined per group: the
mean of the channel variances plus the spread of the channel means), the normalisation (+ SiLU) runs in float32 per
element and is stored in the run dtype; LayerNorm is `mx.fast.layer_norm` (float32 statistics in the kernel);
attention is `fastforks._core.mlx.attention`. The time-embedding bias of every resnet comes from one small matmul
chain per timestep, memoised (`Unet.time_bias`).
"""

# ruff: noqa: ANN401 - the checkpoints' torch tensors

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import attention, fixed_mean, metal_kernel, mx, runtime_scalar, runtime_sizes, tuning
from fastforks.kernels.graph_mlx.ops import auto_layer_norm

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

LAYOUT = "sd2-v1"  # version of `prepare`'s array layout (the conversion cache's file name)
GROUPS = 32
_F32 = mx.float32

# The conversion, in NumPy float64.


def _np(t: Any) -> np.ndarray:
    """A checkpoint tensor (torch or numpy) as float64 numpy."""
    if hasattr(t, "detach"):
        t = t.detach().double().cpu().numpy()
    return np.asarray(t, dtype=np.float64)


class _Out:
    """The arrays `prepare` produces (float32, by name)."""

    def __init__(self) -> None:
        self.arrays: dict[str, mx.array] = {}

    def put(self, k: str, v: np.ndarray) -> None:
        self.arrays[k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))


def _conv(o: _Out, sd: Mapping[str, Any], src: str, dst: str) -> None:
    """A torch convolution `[O, I, kH, kW]` as `[O, kH, kW, I]` (+ bias)."""
    o.put(dst + ".w", _np(sd[src + ".weight"]).transpose(0, 2, 3, 1))
    o.put(dst + ".b", _np(sd[src + ".bias"]))


def _linear(o: _Out, sd: Mapping[str, Any], src: str, dst: str) -> None:
    """A torch linear `[out, in]` (or 1x1 convolution `[out, in, 1, 1]`) as `[in, out]` (+ bias)."""
    w = _np(sd[src + ".weight"])
    o.put(dst + ".w", w.reshape(w.shape[0], -1).T)
    o.put(dst + ".b", _np(sd[src + ".bias"]))


def _norm(o: _Out, sd: Mapping[str, Any], src: str, dst: str) -> None:
    o.put(dst + ".g", _np(sd[src + ".weight"]))
    o.put(dst + ".beta", _np(sd[src + ".bias"]))


def _resnet(o: _Out, sd: Mapping[str, Any], p: str, *, temb: bool) -> None:
    """`ResnetBlock2D`; with `temb`, `conv1`'s bias joins the time-embedding projection's (`.temb.b`)."""
    _norm(o, sd, p + ".norm1", p + ".norm1")
    o.put(p + ".conv1.w", _np(sd[p + ".conv1.weight"]).transpose(0, 2, 3, 1))
    if temb:
        w = _np(sd[p + ".time_emb_proj.weight"])
        o.put(p + ".temb.w", w.T)
        o.put(p + ".temb.b", _np(sd[p + ".time_emb_proj.bias"]) + _np(sd[p + ".conv1.bias"]))
    else:
        o.put(p + ".conv1.b", _np(sd[p + ".conv1.bias"]))
    _norm(o, sd, p + ".norm2", p + ".norm2")
    _conv(o, sd, p + ".conv2", p + ".conv2")
    if p + ".conv_shortcut.weight" in sd:
        _linear(o, sd, p + ".conv_shortcut", p + ".shortcut")


def _folded(sd: Mapping[str, Any], norm: str, lin: str, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """`lin(norm_affine(x))` as `x @ W + b` (`[in, out]`, `[out]`), all times `scale`; `lin` may lack a bias."""
    g, beta = _np(sd[norm + ".weight"]), _np(sd[norm + ".bias"])
    w = _np(sd[lin + ".weight"])
    w = w.reshape(w.shape[0], -1)  # [out, in]
    b = _np(sd[lin + ".bias"]) if lin + ".bias" in sd else np.zeros(w.shape[0])
    return (g[:, None] * w.T) * scale, (w @ beta + b) * scale


def _transformer(o: _Out, sd: Mapping[str, Any], p: str, heads: int, text: np.ndarray) -> None:
    """`Transformer2DModel` (one `BasicTransformerBlock`, linear projections) with the text keys / values."""
    w, b = _folded(sd, p + ".norm", p + ".proj_in")
    o.put(p + ".proj_in.w", w)
    o.put(p + ".proj_in.b", b)
    t = p + ".transformer_blocks.0"
    c = w.shape[1]
    scale = (c // heads) ** -0.5
    qkv = [_folded(sd, t + ".norm1", f"{t}.attn1.to_{n}", scale if n == "q" else 1.0) for n in "qkv"]
    o.put(t + ".attn1.qkv.w", np.concatenate([w for w, _ in qkv], axis=1))
    o.put(t + ".attn1.qkv.b", np.concatenate([b for _, b in qkv]))
    _linear(o, sd, t + ".attn1.to_out.0", t + ".attn1.out")
    w, b = _folded(sd, t + ".norm2", t + ".attn2.to_q", scale)
    o.put(t + ".attn2.q.w", w)
    o.put(t + ".attn2.q.b", b)
    n = text.shape[1]
    for kv in "kv":  # [1, heads, n, d] of the fixed text states
        proj = text[0] @ _np(sd[f"{t}.attn2.to_{kv}.weight"]).T  # [n, C]
        o.put(f"{t}.attn2.{kv}", proj.reshape(n, heads, c // heads).transpose(1, 0, 2)[None])
    _linear(o, sd, t + ".attn2.to_out.0", t + ".attn2.out")
    w, b = _folded(sd, t + ".norm3", t + ".ff.net.0.proj")
    o.put(t + ".ff.proj.w", w)
    o.put(t + ".ff.proj.b", b)
    _linear(o, sd, t + ".ff.net.2", t + ".ff.out")
    _linear(o, sd, p + ".proj_out", p + ".proj_out")


def _count(sd: Mapping[str, Any], prefix: str) -> int:
    """The number of `prefix{i}.` entries (blocks of a ModuleList)."""
    n = 0
    while any(k.startswith(f"{prefix}{n}.") for k in sd):
        n += 1
    return n


def unet_config(sd: Mapping[str, Any], heads: tuple[int, ...]) -> dict[str, Any]:
    """The UNet's structure from its state dict (diffusers names) and the family's attention heads per down block."""
    n = _count(sd, "down_blocks.")
    return {
        "cin": int(sd["conv_in.weight"].shape[1]),
        "cout": int(sd["conv_out.weight"].shape[0]) if "conv_out.weight" in sd else 0,  # 0: a ControlNet encoder
        "channels": [int(sd[f"down_blocks.{i}.resnets.0.conv1.weight"].shape[0]) for i in range(n)],
        "heads": list(heads),
        "down_attn": [f"down_blocks.{i}.attentions.0.norm.weight" in sd for i in range(n)],
        "up_attn": [f"up_blocks.{i}.attentions.0.norm.weight" in sd for i in range(n)],
        "class_embed": "class_embedding.linear_1.weight" in sd,
        "down_layers": _count(sd, "down_blocks.0.resnets."),
        "up_layers": _count(sd, "up_blocks.0.resnets."),
    }


def _up_blocks(o: _Out, sd: Mapping[str, Any], cfg: Mapping[str, Any], p: str, text: np.ndarray) -> None:
    n = len(cfg["channels"])
    for i in range(n):
        b = f"{p}up_blocks.{i}"
        for j in range(cfg["up_layers"]):
            _resnet(o, sd, f"{b}.resnets.{j}", temb=True)
            if cfg["up_attn"][i]:
                _transformer(o, sd, f"{b}.attentions.{j}", cfg["heads"][n - 1 - i], text)
        if i < n - 1 and cfg["up_layers"]:
            _conv(o, sd, f"{b}.upsamplers.0.conv", f"{b}.up")


def prepare_unet(sd: Mapping[str, Any], heads: tuple[int, ...], text: Any, prefix: str = "unet.") -> _Out:
    """The UNet's float32 arrays (`prefix` names) from its diffusers state dict; `text`: `[1, n, cross]` states."""
    cfg = unet_config(sd, heads)
    sd = {prefix + k: v for k, v in sd.items()}
    text = _np(text)
    o = _Out()
    p = prefix
    _conv(o, sd, p + "conv_in", p + "conv_in")
    for e in ["time_embedding", *(["class_embedding"] if cfg["class_embed"] else [])]:
        _linear(o, sd, f"{p}{e}.linear_1", f"{p}{e}.linear_1")
        _linear(o, sd, f"{p}{e}.linear_2", f"{p}{e}.linear_2")
    n = len(cfg["channels"])
    for i in range(n):
        b = f"{p}down_blocks.{i}"
        for j in range(cfg["down_layers"]):
            _resnet(o, sd, f"{b}.resnets.{j}", temb=True)
            if cfg["down_attn"][i]:
                _transformer(o, sd, f"{b}.attentions.{j}", cfg["heads"][i], text)
        if i < n - 1:
            _conv(o, sd, f"{b}.downsamplers.0.conv", f"{b}.down")
    for j in range(2):
        _resnet(o, sd, f"{p}mid_block.resnets.{j}", temb=True)
    _transformer(o, sd, f"{p}mid_block.attentions.0", cfg["heads"][-1], text)
    _up_blocks(o, sd, cfg, p, text)
    if p + "conv_norm_out.weight" in sd:  # not in a ControlNet encoder
        _norm(o, sd, p + "conv_norm_out", p + "conv_norm_out")
        _conv(o, sd, p + "conv_out", p + "conv_out")
    return o


def vae_config(sd: Mapping[str, Any]) -> dict[str, Any]:
    """The VAE's structure from its state dict (the `vae.py` names)."""
    n = _count(sd, "encoder.down_blocks.")
    return {
        "channels": [int(sd[f"encoder.down_blocks.{i}.resnets.0.conv1.weight"].shape[0]) for i in range(n)],
        "enc_layers": _count(sd, "encoder.down_blocks.0.resnets."),
        "dec_layers": _count(sd, "decoder.up_blocks.0.resnets."),
        "latent": int(sd["post_quant_conv.weight"].shape[0]),
    }


def _vae_attention(o: _Out, sd: Mapping[str, Any], p: str) -> None:
    c = int(sd[p + ".query.weight"].shape[0])
    names = ("query", "key", "value")
    qkv = [_folded(sd, p + ".group_norm", f"{p}.{n}", c**-0.5 if n == "query" else 1.0) for n in names]
    o.put(p + ".qkv.w", np.concatenate([w for w, _ in qkv], axis=1))
    o.put(p + ".qkv.b", np.concatenate([b for _, b in qkv]))
    _linear(o, sd, p + ".proj_attn", p + ".out")


def prepare_vae(sd: Mapping[str, Any], prefix: str = "vae.") -> _Out:
    """The VAE's float32 arrays (`prefix` names) from its state dict (the 0.8 attention names of `vae.py`)."""
    cfg = vae_config(sd)
    sd = {prefix + k: v for k, v in sd.items()}
    o = _Out()
    n = len(cfg["channels"])
    e, d = prefix + "encoder.", prefix + "decoder."
    _conv(o, sd, e + "conv_in", e + "conv_in")
    for i in range(n):
        for j in range(cfg["enc_layers"]):
            _resnet(o, sd, f"{e}down_blocks.{i}.resnets.{j}", temb=False)
        if i < n - 1:
            _conv(o, sd, f"{e}down_blocks.{i}.downsamplers.0.conv", f"{e}down_blocks.{i}.down")
    for blk in (e, d):
        for j in range(2):
            _resnet(o, sd, f"{blk}mid_block.resnets.{j}", temb=False)
        _vae_attention(o, sd, f"{blk}mid_block.attentions.0")
    _norm(o, sd, e + "conv_norm_out", e + "conv_norm_out")
    # quant_conv (1x1) after conv_out (3x3): one 3x3 convolution
    wq, bq = _np(sd[prefix + "quant_conv.weight"])[:, :, 0, 0], _np(sd[prefix + "quant_conv.bias"])
    wo, bo = _np(sd[e + "conv_out.weight"]), _np(sd[e + "conv_out.bias"])
    o.put(e + "conv_out.w", np.einsum("qo,oikl->qkli", wq, wo))
    o.put(e + "conv_out.b", wq @ bo + bq)
    _linear(o, sd, prefix + "post_quant_conv", prefix + "post_quant")
    _conv(o, sd, d + "conv_in", d + "conv_in")
    for i in range(n):
        for j in range(cfg["dec_layers"]):
            _resnet(o, sd, f"{d}up_blocks.{i}.resnets.{j}", temb=False)
        if i < n - 1:
            _conv(o, sd, f"{d}up_blocks.{i}.upsamplers.0.conv", f"{d}up_blocks.{i}.up")
    _norm(o, sd, d + "conv_norm_out", d + "conv_norm_out")
    _conv(o, sd, d + "conv_out", d + "conv_out")
    return o


# The forward passes, in MLX.

_STATS = metal_kernel(
    name="sd2_channel_stats",
    input_names=["x", "dims"],
    output_names=["out"],
    source="""
        // partial float32 sums of one channel of one image over every G-th pixel, shifted by its first pixel
        uint c = thread_position_in_grid.x, g = thread_position_in_grid.y, b = thread_position_in_grid.z;
        if (c >= C) return;
        size_t P = dims[0];  // pixels and row groups: runtime values (template values compile per image size)
        uint G = dims[1];
        size_t base = size_t(b) * P * C + c;
        float piv = float(x[base]);
        float s = 0, q = 0;
        for (size_t p = g; p < P; p += G) {
            float v = float(x[base + p * C]) - piv;
            s += v;
            q += v * v;
        }
        size_t o = ((size_t(b) * G + g) * C + c) * 3;
        out[o] = s;
        out[o + 1] = q;
        out[o + 2] = piv;
    """,
)


def group_stats(x: mx.array, eps: float, groups: int = GROUPS) -> tuple[mx.array, mx.array]:
    """`GroupNorm(groups)` of an NHWC map as a float32 `[B, 1, 1, C]` scale and shift: `x * scale + shift`."""
    b, h, w, c = x.shape
    p = h * w
    g = max(1, min(256, p // 256))
    part = _STATS(
        inputs=[x, runtime_sizes(p, g)], template=[("T", x.dtype), ("C", c)],
        grid=(-(-c // 32) * 32, g, b), threadgroup=(32, 1, 1), output_shapes=[(b, g, c, 3)], output_dtypes=[_F32],
    )[0]  # fmt: skip
    tot = part[..., :2].sum(axis=1) / runtime_scalar(p, _F32)  # [B, C, 2]: mean and mean square, shifted
    piv = part[:, 0, :, 2]
    mean_c = piv + tot[..., 0]
    var_c = mx.maximum(tot[..., 1] - mx.square(tot[..., 0]), 0)
    mean_c, var_c = mean_c.reshape(b, groups, c // groups), var_c.reshape(b, groups, c // groups)
    # the channels per group and eps as runtime values: constants would build a kernel per width and norm
    mean = fixed_mean(mean_c, (-1,))
    var = fixed_mean(var_c + mx.square(mean_c - mean), (-1,))
    scale = mx.broadcast_to(mx.rsqrt(var + runtime_scalar(eps, _F32)), mean_c.shape)
    shift = -mean * scale
    return scale.reshape(b, 1, 1, c), shift.reshape(b, 1, 1, c)


STRIP_BYTES = 256 << 20  # most bytes of MLX's Winograd transforms of one row strip of a 3x3 convolution


def conv3x3(x: mx.array, w: mx.array) -> mx.array:
    """A stride-1, padding-1 3x3 convolution (no bias) of NHWC `x`, in row strips one after the other if it is big.

    MLX runs a wide 3x3 convolution on many pixels as Winograd, whose transformed input and product (about
    `4 * pixels * (cin + cout)` elements) dwarf the maps (the VAE's 256 -> 256 at 512x768: 1.6 GB in float16): strips
    of rows with a one-row halo bound that transient, the same result.
    """
    b, h, wd, cin = x.shape
    row = 4 * b * wd * (cin + w.shape[0]) * x.dtype.size
    rows = max(8, STRIP_BYTES // row)
    if h <= rows * 3 // 2:
        return mx.conv2d(x, w, padding=1)
    outs: list[mx.array] = []
    for r0 in range(0, h, rows):
        r1 = min(h, r0 + rows)
        xs = x[:, max(0, r0 - 1) : min(h, r1 + 1)]
        xs = mx.pad(xs, [(0, 0), (int(r0 == 0), int(r1 == h)), (0, 0), (0, 0)])
        if outs:
            xs = mx.depends(xs, outs[-1])
        outs.append(mx.conv2d(xs, w, padding=(0, 1)))
    return mx.concatenate(outs, axis=1)


def _norm_act(x: mx.array, scale: mx.array, shift: mx.array, *, silu: bool) -> mx.array:
    y = x.astype(_F32) * scale + shift
    if silu:
        y = y * mx.sigmoid(y)
    return y.astype(x.dtype)


class Net:
    """The arrays of one SD2 network (`prepare_*` names, in the run dtype) and the shared layer operations."""

    def __init__(self, p: dict[str, mx.array], dtype: mx.Dtype) -> None:
        """Wrap the arrays `p` of the run dtype `dtype`."""
        self.p, self.dtype = p, dtype

    def conv(self, x: mx.array, k: str, stride: int = 1, pad: int = 1) -> mx.array:
        """Convolution `k` (+ bias); a 1x1 one unpadded, a stride-1 3x3 one in row strips (`conv3x3`)."""
        w = self.p[k + ".w"]
        if w.shape[1] == 1:
            return mx.conv2d(x, w) + self.p[k + ".b"]
        if stride == 1 and pad == 1:
            return conv3x3(x, w) + self.p[k + ".b"]
        return mx.conv2d(x, w, stride=stride, padding=pad) + self.p[k + ".b"]

    def linear(self, x: mx.array, k: str) -> mx.array:
        """`x @ W + b` of linear `k`."""
        return mx.addmm(self.p[k + ".b"], x, self.p[k + ".w"])

    def norm(self, x: mx.array, k: str | None, eps: float, *, silu: bool) -> mx.array:
        """GroupNorm (affine `k`, or none: folded into the next layer), optionally SiLU, in `x`'s dtype."""
        scale, shift = group_stats(x, eps)
        if k is not None:
            g, beta = self.p[k + ".g"].astype(_F32), self.p[k + ".beta"].astype(_F32)
            scale, shift = scale * g, shift * g + beta
        return _norm_act(x, scale, shift, silu=silu)

    def resnet(self, x: mx.array, k: str, eps: float, tbias: mx.array | None = None) -> mx.array:
        """`ResnetBlock2D`; `tbias`: the `[B, 1, 1, C]` time-embedding bias (with `conv1`'s), else `conv1`'s bias."""
        h = conv3x3(self.norm(x, k + ".norm1", eps, silu=True), self.p[k + ".conv1.w"])
        h = h + (self.p[k + ".conv1.b"] if tbias is None else tbias)
        h = self.conv(self.norm(h, k + ".norm2", eps, silu=True), k + ".conv2")
        if k + ".shortcut.w" in self.p:
            x = self.linear(x, k + ".shortcut")
        return x + h

    @staticmethod
    def up2(x: mx.array, size: tuple[int, int] | None = None) -> mx.array:
        """Nearest 2x (or to `size`: 2x, cropped; the same pixels as torch's nearest to that size)."""
        b, h, w, c = x.shape
        y = mx.broadcast_to(x[:, :, None, :, None, :], (b, h, 2, w, 2, c)).reshape(b, 2 * h, 2 * w, c)
        if size is not None and (size[0] != 2 * h or size[1] != 2 * w):
            y = y[:, : size[0], : size[1]]
        return y


class Unet(Net):
    """`UNet2DConditionModel` of `prepare_unet` / `unet_config`; one forward per denoising step."""

    def __init__(self, p: dict[str, mx.array], cfg: Mapping[str, Any], dtype: mx.Dtype, prefix: str = "unet.") -> None:
        """The UNet of `prepare_unet`'s arrays `p` and `unet_config`'s `cfg`."""
        super().__init__(p, dtype)
        self.cfg, self.pre = cfg, prefix
        self.resnets = [k[: -len(".temb.w")] for k in p if k.startswith(prefix) and k.endswith(".temb.w")]
        self._bias: dict[tuple[int, bytes | None], dict[str, mx.array]] = {}

        def run(x: mx.array, *tb: mx.array) -> mx.array:
            return self.forward(x, dict(zip(self.resnets, tb, strict=True)))

        self.run: Callable[..., mx.array] = mx.compile(run) if tuning().compile_steps else run

    def time_bias(self, t: int, labels: np.ndarray | None = None) -> dict[str, mx.array]:
        """Every resnet's `[B or 1, 1, 1, C]` time-embedding bias at timestep `t` (memoised; `labels`: class labels)."""
        key = (int(t), None if labels is None else np.ascontiguousarray(labels, np.float32).tobytes())
        if key not in self._bias:
            dim = self.cfg["channels"][0]
            half = dim // 2
            exponent = -math.log(10000) * np.arange(0, half, dtype=np.float32) / half
            emb = np.float32(t) * np.exp(exponent.astype(np.float32)).astype(np.float32)
            feats = mx.array(np.concatenate([np.cos(emb), np.sin(emb)])[None].astype(np.float32)).astype(self.dtype)
            temb = self.embed(feats, "time_embedding")
            if labels is not None:
                temb = temb + self.embed(mx.array(np.asarray(labels, np.float32)).astype(self.dtype), "class_embedding")
            s = nn_silu(temb)
            out = {k: self.linear(s, k + ".temb")[:, None, None, :] for k in self.resnets}
            mx.eval(out)
            self._bias[key] = out
        return self._bias[key]

    def embed(self, x: mx.array, k: str) -> mx.array:
        """`TimestepEmbedding` `k`: linear, SiLU, linear."""
        k = self.pre + k
        return self.linear(nn_silu(self.linear(x, k + ".linear_1")), k + ".linear_2")

    def __call__(self, x: mx.array, t: int, labels: np.ndarray | None = None) -> mx.array:
        """`[B, h, w, cin]` latents at timestep `t` -> `[B, h, w, cout]` (lazy)."""
        tb = self.time_bias(t, labels)
        return self.run(x, *(tb[k] for k in self.resnets))

    def transformer(self, x: mx.array, k: str, heads: int) -> mx.array:
        """`Transformer2DModel` with its one `BasicTransformerBlock` (cross-attention to the fixed text)."""
        b, h, w, c = x.shape
        t = self.linear(self.norm(x, None, 1e-6, silu=False).reshape(b, h * w, c), k + ".proj_in")
        k = k + ".transformer_blocks.0"
        d = c // heads
        n = h * w

        def split(a: mx.array) -> mx.array:
            return a.reshape(b, n, heads, d).transpose(0, 2, 1, 3)

        def merge(a: mx.array) -> mx.array:
            return a.transpose(0, 2, 1, 3).reshape(b, n, c)

        qkv = self.linear(auto_layer_norm(t, None, None, 1e-5), k + ".attn1.qkv")
        q, kk, v = (split(qkv[..., i * c : (i + 1) * c]) for i in range(3))
        t = self.linear(merge(attention(q, kk, v, scale=1.0)), k + ".attn1.out") + t
        q = split(self.linear(auto_layer_norm(t, None, None, 1e-5), k + ".attn2.q"))
        kt, vt = self.p[k + ".attn2.k"], self.p[k + ".attn2.v"]
        kt, vt = (mx.broadcast_to(a, (b, *a.shape[1:])) for a in (kt, vt))
        t = self.linear(merge(attention(q, kt, vt, scale=1.0)), k + ".attn2.out") + t
        g = self.linear(auto_layer_norm(t, None, None, 1e-5), k + ".ff.proj")
        inner = g.shape[-1] // 2
        t = self.linear(g[..., :inner] * gelu(g[..., inner:]), k + ".ff.out") + t
        return self.linear(t, k[: -len(".transformer_blocks.0")] + ".proj_out").reshape(b, h, w, c) + x

    def encode(self, x: mx.array, tb: Mapping[str, mx.array]) -> tuple[mx.array, list[mx.array]]:
        """`conv_in`, the down blocks and the mid block -> (mid output, skips)."""
        p, cfg = self.pre, self.cfg
        n = len(cfg["channels"])
        x = self.conv(x, p + "conv_in")
        skips = [x]
        for i in range(n):
            b = f"{p}down_blocks.{i}"
            for j in range(cfg["down_layers"]):
                r = f"{b}.resnets.{j}"
                x = self.resnet(x, r, 1e-5, tb[r])
                if cfg["down_attn"][i]:
                    x = self.transformer(x, f"{b}.attentions.{j}", cfg["heads"][i])
                skips.append(x)
            if i < n - 1:
                x = self.conv(x, b + ".down", stride=2)
                skips.append(x)
        m = p + "mid_block"
        x = self.resnet(x, m + ".resnets.0", 1e-5, tb[m + ".resnets.0"])
        x = self.transformer(x, m + ".attentions.0", cfg["heads"][-1])
        return self.resnet(x, m + ".resnets.1", 1e-5, tb[m + ".resnets.1"]), skips

    def decode(self, x: mx.array, skips: list[mx.array], tb: Mapping[str, mx.array]) -> mx.array:
        """The up blocks on the skips, `conv_norm_out`, SiLU, `conv_out`."""
        p, cfg = self.pre, self.cfg
        n = len(cfg["channels"])
        for i in range(n):
            b = f"{p}up_blocks.{i}"
            for j in range(cfg["up_layers"]):
                r = f"{b}.resnets.{j}"
                x = self.resnet(mx.concatenate([x, skips.pop()], axis=-1), r, 1e-5, tb[r])
                if cfg["up_attn"][i]:
                    x = self.transformer(x, f"{b}.attentions.{j}", cfg["heads"][n - 1 - i])
            if i < n - 1:
                x = self.conv(self.up2(x, tuple(skips[-1].shape[1:3])), b + ".up")
        return self.conv(self.norm(x, p + "conv_norm_out", 1e-5, silu=True), p + "conv_out")

    def forward(
        self,
        x: mx.array,
        tb: Mapping[str, mx.array],
        residuals: tuple[list[mx.array], mx.array] | None = None,
    ) -> mx.array:
        """The whole UNet; `residuals`: a ControlNet's (skips, mid output), added as diffusers adds them."""
        x, skips = self.encode(x, tb)
        if residuals is not None:
            skips = [s + r for s, r in zip(skips, residuals[0], strict=True)]
            x = x + residuals[1]
        return self.decode(x, skips, tb)


def nn_silu(x: mx.array) -> mx.array:
    """SiLU."""
    return x * mx.sigmoid(x)


def gelu(x: mx.array) -> mx.array:
    """`F.gelu` (erf), in float32."""
    xf = x.astype(_F32)
    return (0.5 * xf * (1.0 + mx.erf(xf * (1.0 / math.sqrt(2.0))))).astype(x.dtype)


class Vae(Net):
    """`AutoencoderKL` of `prepare_vae` / `vae_config`: image `[B, H, W, 3]` in `[-1, 1]` <-> latent at 1/8."""

    EPS = 1e-6

    def __init__(self, p: dict[str, mx.array], cfg: Mapping[str, Any], dtype: mx.Dtype, prefix: str = "vae.") -> None:
        """The VAE of `prepare_vae`'s arrays `p` and `vae_config`'s `cfg`."""
        super().__init__(p, dtype)
        self.cfg, self.pre = cfg, prefix
        compile_ = mx.compile if tuning().compile_steps else (lambda f: f)
        self.encode_moments: Callable[[mx.array], mx.array] = compile_(self._encode)
        self.decode: Callable[[mx.array], mx.array] = compile_(self._decode)

    def encode_mean(self, x: mx.array) -> mx.array:
        """The latent posterior's mean (unscaled)."""
        return self.encode_moments(x)[..., : self.cfg["latent"]]

    def attention(self, x: mx.array, k: str) -> mx.array:
        """The mid block's single-head self-attention over all pixels (GroupNorm affine folded into q / k / v)."""
        b, h, w, c = x.shape
        t = self.norm(x, None, self.EPS, silu=False).reshape(b, h * w, 1, c).transpose(0, 2, 1, 3)
        qkv = self.linear(t, k + ".qkv")
        o = attention(qkv[..., :c], qkv[..., c : 2 * c], qkv[..., 2 * c :], scale=1.0)
        return self.linear(o, k + ".out").reshape(b, h, w, c) + x

    def mid(self, x: mx.array, k: str) -> mx.array:
        """The mid block: resnet, attention, resnet."""
        x = self.resnet(x, k + ".resnets.0", self.EPS)
        x = self.attention(x, k + ".attentions.0")
        return self.resnet(x, k + ".resnets.1", self.EPS)

    def _encode(self, x: mx.array) -> mx.array:
        """`quant_conv(encoder(x))`: `[B, H, W, 3]` -> moments `[B, H/8, W/8, 2 * latent]`."""
        e, cfg = self.pre + "encoder.", self.cfg
        n = len(cfg["channels"])
        x = self.conv(x, e + "conv_in")
        for i in range(n):
            for j in range(cfg["enc_layers"]):
                x = self.resnet(x, f"{e}down_blocks.{i}.resnets.{j}", self.EPS)
            if i < n - 1:
                x = mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)])
                x = self.conv(x, f"{e}down_blocks.{i}.down", stride=2, pad=0)
        x = self.mid(x, e + "mid_block")
        return self.conv(self.norm(x, e + "conv_norm_out", self.EPS, silu=True), e + "conv_out")

    def _decode(self, z: mx.array) -> mx.array:
        """`decoder(post_quant_conv(z))`: latent `[B, h, w, latent]` -> `[B, 8h, 8w, 3]`."""
        d, cfg = self.pre + "decoder.", self.cfg
        n = len(cfg["channels"])
        x = self.conv(self.linear(z, self.pre + "post_quant"), d + "conv_in")
        x = self.mid(x, d + "mid_block")
        for i in range(n):
            for j in range(cfg["dec_layers"]):
                x = self.resnet(x, f"{d}up_blocks.{i}.resnets.{j}", self.EPS)
            if i < n - 1:
                x = self.conv(self.up2(x), f"{d}up_blocks.{i}.up")
        return self.conv(self.norm(x, d + "conv_norm_out", self.EPS, silu=True), d + "conv_out")


# Loading.

CONTROL = "controlnet."  # key prefix of a ControlNet encoder next to the UNet
HEADS = (5, 10, 20, 20)  # SD2's attention heads per down block (head dim 64)


def load(ctx: Any, prompt: list[int], heads: tuple[int, ...] = HEADS) -> tuple[Unet, Vae]:
    """The variant's UNet (file 0) and VAE (file 1) in `ctx.dtype`, the text states of the empty `prompt` folded in.

    Converted once (`convert_cached`), then read from the cache.
    """
    unet, vae, _ = _load(ctx, prompt, heads, None)
    return unet, vae


def load_control(
    ctx: Any, prompt: list[int], control_file: int, heads: tuple[int, ...] = HEADS
) -> tuple[Unet, Vae, Unet]:
    """`load`, plus a ControlNet encoder (a UNet without up blocks; file `control_file`, prefix `controlnet.`)."""
    unet, vae, control = _load(ctx, prompt, heads, control_file)
    if control is None:
        msg = "the ControlNet encoder was not loaded"
        raise RuntimeError(msg)
    return unet, vae, control


def _load(
    ctx: Any, prompt: list[int], heads: tuple[int, ...], control_file: int | None
) -> tuple[Unet, Vae, Unet | None]:
    from fastforks._core.mlx import convert_cached, read_ahead_weights  # noqa: PLC0415 - the cache module

    def build() -> tuple[dict[str, mx.array], dict[str, Any]]:
        read_ahead_weights(ctx, 0, 1, *(() if control_file is None else (control_file,)))  # the order they are read
        from fastforks.shared.sd2.torch_net import old_attention_names, text_states  # noqa: PLC0415 - torch, on a miss

        text = text_states(ctx, prompt)
        usd = ctx.state_dict(0, strip="")
        arrays = prepare_unet(usd, heads, text).arrays
        cfg: dict[str, Any] = {"unet": unet_config(usd, heads)}
        del usd
        vsd = {old_attention_names(k): v for k, v in ctx.state_dict(1, strip="").items()}
        arrays |= prepare_vae(vsd).arrays
        cfg |= {"vae": vae_config(vsd), "prompt": list(prompt)}
        if control_file is not None:
            csd = ctx.state_dict(control_file, strip="")
            arrays |= prepare_unet(csd, heads, text, CONTROL).arrays
            cfg["control"] = unet_config(csd, heads)
        return arrays, cfg

    tag = f"{LAYOUT}-p{len(prompt)}-h{'.'.join(map(str, heads))}" + ("" if control_file is None else "-ctl")
    conv = convert_cached(ctx, tag, build, dtype=ctx.dtype, sources=(_SOURCE, _EMPTY_TEXT))
    dtype = mx.float16 if ctx.dtype == "float16" else mx.float32
    control = None if control_file is None else Unet(conv.arrays, conv.config["control"], dtype, CONTROL)
    return Unet(conv.arrays, conv.config["unet"], dtype), Vae(conv.arrays, conv.config["vae"], dtype), control


_SOURCE = Path(__file__)  # the conversion code: its hash joins the cache key, as the text states' does
_EMPTY_TEXT = _SOURCE.with_name("empty_text.npz")

# Host helpers.


_BLOCK = 16  # torch's vectorised normal sampler: Box-Muller on blocks of 16 uniforms


def randn(shape: tuple[int, ...], seed: int, draws: int = 1) -> list[np.ndarray]:
    """`torch.randn(shape, generator=torch.Generator().manual_seed(seed))` `draws` times, in NumPy (float32).

    torch's CPU normal sampler: MT19937 seeded as `std::mt19937(seed)`, one 24-bit uniform per element, then
    Box-Muller on blocks of 16 (the first 8 the radii, the last 8 the angles), the last 16 values drawn again when
    the size is not a multiple of 16. The values equal torch's up to the last float32 bit of `log` / `cos` / `sin`
    (max 2e-6 measured), torch-free.
    """
    n = int(np.prod(shape))
    gen = np.random.MT19937(0)
    gen._legacy_seeding(seed)  # noqa: SLF001 - `std::mt19937(seed)`'s state (init_genrand)

    def uniform(k: int) -> np.ndarray:
        r = gen.random_raw(k).astype(np.uint64) & ((1 << 24) - 1)
        return (r.astype(np.float64) * 2.0**-24).astype(np.float32)

    def box_muller(u: np.ndarray) -> np.ndarray:  # [m, 16] -> [m, 16]
        radius = np.sqrt(np.float32(-2.0) * np.log(np.float32(1.0) - u[:, :8]))
        theta = np.float32(2.0 * math.pi) * u[:, 8:]
        return np.concatenate([radius * np.cos(theta), radius * np.sin(theta)], axis=1)

    out = []
    for _ in range(draws):
        if n < _BLOCK:  # torch's scalar path, not reimplemented
            msg = f"randn: {n} elements (fewer than {_BLOCK}) are not supported"
            raise ValueError(msg)
        d = uniform(n)
        m = n - n % _BLOCK
        d[:m] = box_muller(d[:m].reshape(-1, _BLOCK)).ravel()
        if n % _BLOCK:
            d[n - _BLOCK :] = box_muller(uniform(_BLOCK)[None])[0]
        out.append(d.reshape(shape).astype(np.float32))
    return out
