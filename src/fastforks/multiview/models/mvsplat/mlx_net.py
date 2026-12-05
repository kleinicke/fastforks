"""MVSplat on Apple MLX, written in `mlx.core` operations: `MlxMvsplat(sd, dtype)(images, k_norm, c2w, near, far)`.

The maths of `model.Net.forward` (upstream `EncoderCostVolume` up to the Gaussian head), channels last, built from the
checkpoint's state dict (the encoder's keys): all views are one batch.

- the UniMatch CNN (instance norms from float32 statistics, a multiply-add in float32 with the ReLU and the residual
  fused) and the six-block multi-view transformer in window order: one gather per block moves the tokens between the
  plain and the shifted windows, one GEMM per block projects q, k, v of the self layer and k, v of the cross layer, the
  other views' keys and values are one gather, and the windows are the heads of one fused attention (head size 128)
  with the shifted-window mask (-100, tiled over the keys as upstream's `repeat`);
- the plane-sweep cost volume: the geometry folds on the host in float64 (`k R inv(k)` and `k t` per view pair), one
  kernel computes the sampling positions in float32 (`pix = A * depth + t`), takes the bilinear taps of the other
  views' features, and multiplies and sums over the channels and the views (no grid, no warped volume); the volume is
  float32 and cast afterwards;
- the cost-volume U-Net and the depth-refinement U-Net (post-norm residual blocks, GroupNorm from float32 statistics
  with the activation and the residual fused, cross-view attention over the views' merged tokens);
- the Gaussian head and the disparity head; the depth softmax, the expected disparity and the final depth are float32.

The Gaussian parameter decode stays on the host (`model.gaussians`).
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import attention, metal_kernel, mx, runtime_sizes
from fastforks.kernels.graph_mlx import ops
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_flow as mf
from fastforks.shared import mlx_graph as mg

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

__all__ = ["LAYOUT", "SOURCES", "MlxMvsplat"]

LAYOUT = "mvsplat-mlx-1"
SOURCES = (Path(__file__), Path(mf.__file__))

FEATURES = 128  # as `model.FEATURES`
CANDIDATES = 128  # as `model.CANDIDATES`
SPLITS = 2  # as `model.SPLITS`
HEAD_CHANNELS = 32  # the U-Nets' attention head size
MEAN = (0.485, 0.456, 0.406)  # as `model.MEAN`, `model.STD`
STD = (0.229, 0.224, 0.225)
_SQRT1_2 = 1 / math.sqrt(2)


# --- element-wise helpers ---------------------------------------------------------------------------------------------


def _act(name: str, y: mx.array) -> mx.array:
    """The activation `name` of a float32 array."""
    if name == "relu":
        return mx.maximum(y, 0)
    if name == "silu":
        return y * mx.sigmoid(y)
    if name == "gelu":
        return 0.5 * y * (1 + mx.erf(y * _SQRT1_2))
    return y


@functools.cache
def _apply(act: str, res: str) -> Callable[..., mx.array]:
    """`act(x * scale + shift)` of a `[N, H, W, C]` map in float32, the residual `res` ("pre", "post", "") fused."""
    if res:

        def run(x: mx.array, scale: mx.array, shift: mx.array, r: mx.array) -> mx.array:
            y = x.astype(mx.float32) * scale + shift
            if res == "pre":
                y = y + r.astype(mx.float32)
            y = _act(act, y)
            if res == "post":
                y = y + r.astype(mx.float32)
            return y.astype(x.dtype)

    else:

        def run(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array:
            return _act(act, x.astype(mx.float32) * scale + shift).astype(x.dtype)

    return mx.compile(run)


@functools.cache
def _group_params(groups: int, eps: float) -> Callable[..., tuple[mx.array, mx.array]]:
    """`(mean_c, var_c [N, C], weight, bias)` -> the per-channel (scale, shift) `[N, 1, 1, C]` of a GroupNorm."""

    def run(mean_c: mx.array, var_c: mx.array, w: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
        n, c = mean_c.shape
        m = mean_c.reshape(n, groups, c // groups)
        # the means as MLX computes them (sum times 1 / count), the factor an array: a scalar is written into the fused
        # kernel's source (one Metal library per channel width, each about 0.25 s of a first-ever call)
        inv = mx.full((n, groups, 1), 1.0 / (c // groups), mx.float32)
        mean = m.sum(-1, keepdims=True) * inv
        var = (var_c.reshape(n, groups, c // groups) + mx.square(m - mean)).sum(-1, keepdims=True) * inv
        rstd = mx.rsqrt(var + eps)
        scale = mx.broadcast_to(rstd, m.shape).reshape(n, c) * w.astype(mx.float32)
        shift = b.astype(mx.float32) - mx.broadcast_to(mean, m.shape).reshape(n, c) * scale
        return scale[:, None, None, :], shift[:, None, None, :]

    return mx.compile(run)


@mx.compile
def _gelu(x: mx.array) -> mx.array:
    """Exact GELU (`nn.GELU()`), one kernel."""
    return x * (1 + mx.erf(x * _SQRT1_2)) / 2


@mx.compile
def _add_relu(x: mx.array, y: mx.array) -> mx.array:
    return mx.maximum(x + y, 0)


@mx.compile
def _normalize(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array:
    return x * scale + shift


_STATS = metal_kernel(
    name="mvsplat_view_stats",
    input_names=["x", "dims"],
    output_names=["out"],
    source="""
        // partial sums of 4 channels over every G-th row of a view, shifted by the view's first row (no cancellation)
        uint cv = thread_position_in_grid.x, g = thread_position_in_grid.y, n = thread_position_in_grid.z;
        size_t P = dims[0];  // pixels and row groups: runtime values (template values compile per image size)
        uint G = dims[1];
        const device vec<T, 4>* x4 = (const device vec<T, 4>*)x + size_t(n) * P * (C / 4);
        float4 piv = float4(x4[cv]);
        float4 s = float4(0.0f), q = float4(0.0f);
        for (size_t p = g; p < P; p += G) {
            float4 v = float4(x4[p * (C / 4) + cv]) - piv;
            s += v;
            q += v * v;
        }
        device float4* o = (device float4*)out + ((size_t(n) * G + g) * (C / 4) + cv) * 2;
        o[0] = s;
        o[1] = q;
    """,
)


def _view_stats(x: mx.array) -> tuple[mx.array, mx.array]:
    """Float32 per-view, per-channel mean and (biased) variance `[N, C]` of an NHWC map (one launch for all views)."""
    n, h, w, c = x.shape
    p = h * w
    g = max(1, min(1024, p // 16))
    lanes = c // 4
    part = _STATS(
        inputs=[x, runtime_sizes(p, g)], template=[("T", x.dtype), ("C", c)], grid=(lanes, g, n),
        threadgroup=(lanes, max(1, min(g, 256 // lanes)), 1), output_shapes=[(n, g, lanes, 2, 4)],
        output_dtypes=[mx.float32],
    )[0]  # fmt: skip
    tot = (part.sum(axis=1) / p).transpose(0, 2, 1, 3).reshape(n, 2, c)  # mean and mean of squares, shifted
    mean = x[:, 0, 0, :].astype(mx.float32) + tot[:, 0]
    return mean, mx.maximum(tot[:, 1] - mx.square(tot[:, 0]), 0)


class _GroupNorm:
    """`nn.GroupNorm(groups, C)` of an NHWC map from float32 statistics, the activation and a residual fused."""

    def __init__(self, sd: Mapping[str, Any], name: str, dtype: mx.Dtype, groups: int) -> None:
        c = int(sd[f"{name}.weight"].shape[0])
        self.groups, self.channels = groups, c
        self.w = mf.put((c,), dtype, lambda: mf.np64(sd[f"{name}.weight"]))
        self.b = mf.put((c,), dtype, lambda: mf.np64(sd[f"{name}.bias"]))

    def __call__(self, x: mx.array, act: str = "", res: mx.array | None = None, mode: str = "post") -> mx.array:
        """The norm of `x`, then `act`; `res` is added after (mode "post") or before (mode "pre") the activation."""
        mean, var = _view_stats(x)
        scale, shift = _group_params(self.groups, 1e-5)(mean, var, self.w, self.b)
        if res is None:
            return _apply(act, "")(x, scale, shift)
        return _apply(act, mode)(x, scale, shift, res)


def _instance_norm(x: mx.array, act: str = "", res: mx.array | None = None, mode: str = "pre") -> mx.array:
    """`InstanceNorm2d` (no affine, eps 1e-5) of an NHWC map: float32 statistics and multiply-add."""
    mean, var = _view_stats(x)
    rstd = mx.rsqrt(var + 1e-5)
    scale, shift = rstd[:, None, None, :], (-mean * rstd)[:, None, None, :]
    if res is None:
        return _apply(act, "")(x, scale, shift)
    return _apply(act, mode)(x, scale, shift, res)


def _position(h: int, w: int, splits: int, channels: int) -> np.ndarray:
    """`PositionEmbeddingSine`'s positions `[h, w, C]`: each of the `splits` x `splits` windows its own."""
    hs, ws = h // splits, w // splits
    feats = channels // 2
    eps, scale = 1e-6, 2 * math.pi
    y = np.arange(1, hs + 1, dtype=np.float32)[:, None].repeat(ws, 1)
    x = np.arange(1, ws + 1, dtype=np.float32)[None].repeat(hs, 0)
    y, x = y / (hs + eps) * scale, x / (ws + eps) * scale
    dim = np.arange(feats, dtype=np.float32)
    dim = (10000 ** (2 * (dim // 2) / feats)).astype(np.float32)
    px, py = x[..., None] / dim, y[..., None] / dim
    px = np.stack((np.sin(px[..., 0::2]), np.cos(px[..., 1::2])), -1).reshape(hs, ws, -1)
    py = np.stack((np.sin(py[..., 0::2]), np.cos(py[..., 1::2])), -1).reshape(hs, ws, -1)
    return np.tile(np.concatenate((py, px), -1), (splits, splits, 1)).astype(np.float32)


# --- the CNN ----------------------------------------------------------------------------------------------------------


class _ResidualBlock:
    """UniMatch's `ResidualBlock` (instance norms, bias-free convs): `relu(down(x) + y)`."""

    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype, stride: int) -> None:
        self.conv1 = mf.conv(sd, f"{p}.conv1", dtype, stride=stride, bias=False)
        self.conv2 = mf.conv(sd, f"{p}.conv2", dtype, bias=False)
        has_down = f"{p}.downsample.0.weight" in sd
        self.down = mf.conv(sd, f"{p}.downsample.0", dtype, stride=stride, bias=False) if has_down else None

    def __call__(self, x: mx.array) -> mx.array:
        y = _instance_norm(self.conv1(x), "relu")
        y = _instance_norm(self.conv2(y), "relu")
        if self.down is None:
            return _add_relu(x, y)
        return _instance_norm(self.down(x), "relu", y, "pre")


class _Cnn:
    """`CNNEncoder(output_dim=128, num_output_scales=0)`: NHWC images (normalised) -> 1/4 features."""

    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype) -> None:
        self.stem = mf.conv(sd, f"{p}.conv1", dtype, stride=2, padding=3, bias=False)
        self.blocks = [
            _ResidualBlock(sd, f"{p}.{layer}.{i}", dtype, 2 if layer == "layer2" and i == 0 else 1)
            for layer in ("layer1", "layer2", "layer3")
            for i in range(2)
        ]
        self.out = mf.conv(sd, f"{p}.conv2", dtype)

    def __call__(self, x: mx.array) -> mx.array:
        x = _instance_norm(self.stem(x), "relu")
        for blk in self.blocks:
            x = blk(x)
        return self.out(x)


# --- the multi-view transformer ---------------------------------------------------------------------------------------


def _split(a: np.ndarray, k: int) -> np.ndarray:
    """`split_feature` of an `[h, w]` map: its windows `[k * k, hs * ws]` flattened (window-major, raster inside)."""
    h, w = a.shape
    return a.reshape(k, h // k, k, w // k).transpose(0, 2, 1, 3).reshape(-1)


class _Mode:
    """One window mode (plain or shifted) of a feature size: the token order, the mask and the keys' gathers."""

    def __init__(self, h: int, w: int, views: int, *, shifted: bool, dtype: mx.Dtype) -> None:
        k = SPLITS
        hs, ws = h // k, w // k
        self.windows, self.length = k * k, hs * ws
        raster = np.arange(h * w).reshape(h, w)
        sh, sw = (hs // 2, ws // 2) if shifted else (0, 0)
        self.order = _split(np.roll(raster, (-sh, -sw), (0, 1)), k)  # window order -> raster index
        self.mask_self = self.mask_cross = None
        m = views - 1
        if shifted:
            ids = np.zeros((h, w))
            cnt = 0
            for hsl in (slice(0, -hs), slice(-hs, -sh), slice(-sh, None)):
                for wsl in (slice(0, -ws), slice(-ws, -sw), slice(-sw, None)):
                    ids[hsl, wsl] = cnt
                    cnt += 1
            win = _split(ids, k).reshape(k * k, hs * ws)
            diff = win[:, None, :] - win[:, :, None]
            mask = np.where(diff != 0, -100.0, 0.0).astype(np.float32)  # [K*K, L, L]
            self.mask_self = mx.array(mask[None]).astype(dtype)
            self.mask_cross = mx.array(np.tile(mask, (1, 1, m))[None]).astype(dtype)  # upstream's `repeat(1, 1, m)`
        # the keys of view v: the other views' tokens of the same window, token-major then view (`[V, KK, L * m]`)
        n = h * w
        others = np.array([[u for u in range(views) if u != v] for v in range(views)])  # [V, m]
        pos = np.arange(self.windows * self.length).reshape(self.windows, self.length)
        idx = others[:, None, None, :] * n + pos[None, :, :, None]  # [V, KK, L, m]
        self.gather = mx.array(idx.reshape(-1).astype(np.int32))


class _Transformer:
    """`MultiViewFeatureTransformer` (6 blocks, d 128, one head, 2 x 2 windows, shifts on odd blocks)."""

    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype) -> None:
        c = FEATURES
        self.dtype = dtype
        self.layers: list[dict[str, Any]] = []
        for i in range(6):
            sa, ca = f"{p}.layers.{i}.self_attn", f"{p}.layers.{i}.cross_attn_ffn"

            def lin(*names: str) -> mx.array:
                return mf.put(
                    (c, c * len(names)), dtype, lambda: np.concatenate([mf.np64(sd[f"{n}.weight"]).T for n in names], 1)
                )

            def vec(name: str) -> mx.array:
                return mf.put((c,), dtype, lambda: mf.np64(sd[name]))

            self.layers.append({
                "qkv": lin(f"{sa}.q_proj", f"{sa}.k_proj", f"{sa}.v_proj", f"{ca}.k_proj", f"{ca}.v_proj"),
                "q_cross": lin(f"{ca}.q_proj"),
                "merge_s": lin(f"{sa}.merge"),
                "merge_c": lin(f"{ca}.merge"),
                "norm1_s": (vec(f"{sa}.norm1.weight"), vec(f"{sa}.norm1.bias")),
                "norm1_c": (vec(f"{ca}.norm1.weight"), vec(f"{ca}.norm1.bias")),
                "norm2": (vec(f"{ca}.norm2.weight"), vec(f"{ca}.norm2.bias")),
                "fc1": mf.put((2 * c, 8 * c), dtype, lambda: mf.np64(sd[f"{ca}.mlp.0.weight"]).T),  # noqa: B023
                "fc2": mf.put((8 * c, c), dtype, lambda: mf.np64(sd[f"{ca}.mlp.2.weight"]).T),  # noqa: B023
            })  # fmt: skip

    def __call__(self, tokens: mx.array, h: int, w: int) -> mx.array:
        """Raster tokens `[V, h * w, C]` (positions added) -> the transformed raster tokens."""
        v = tokens.shape[0]
        modes = [_Mode(h, w, v, shifted=s, dtype=self.dtype) for s in (False, True)]
        raster_of = [m.order for m in modes]
        inverse = [np.argsort(o) for o in raster_of]
        plain_to_shifted = mx.array(inverse[0][raster_of[1]].astype(np.int32))  # shifted position -> plain position
        shifted_to_plain = mx.array(inverse[1][raster_of[0]].astype(np.int32))
        back = mx.array(inverse[1].astype(np.int32))
        x = mx.take(tokens, mx.array(raster_of[0].astype(np.int32)), axis=1)
        pending: mx.array | None = None
        for i, layer in enumerate(self.layers):
            if i % 2 == 1:
                x = mx.take(x, plain_to_shifted, axis=1)
            elif i:
                x = mx.take(x, shifted_to_plain, axis=1)
            x = self._block(layer, x, modes[i % 2])
            mx.async_eval(x)  # one block in flight: a lazy stack of blocks holds every block's temporaries
            if pending is not None:
                mx.eval(pending)
            pending = x
        return mx.take(x, back, axis=1)

    @staticmethod
    def _block(p: dict[str, Any], x: mx.array, mode: _Mode) -> mx.array:
        v, n, c = x.shape
        kk, length = mode.windows, mode.length
        m = v - 1
        proj = x @ p["qkv"]  # [V, N, 5C]: q, k, v of the self layer, k, v of the cross layer
        heads = (v, kk, length, c)
        q, k, val = (proj[..., j * c : (j + 1) * c].reshape(heads) for j in range(3))
        att = attention(q, k, val, scale=c**-0.5, mask=mode.mask_self).reshape(v, n, c)
        w, b = p["norm1_s"]
        mid = x + auto_layer_norm(att @ p["merge_s"], w, b, 1e-5)
        kv = mx.take(proj[..., 3 * c :].reshape(v * n, 2 * c), mode.gather, axis=0).reshape(v, kk, length * m, 2 * c)
        qc = (mid @ p["q_cross"]).reshape(heads)
        att = attention(qc, kv[..., :c], kv[..., c:], scale=c**-0.5, mask=mode.mask_cross).reshape(v, n, c)
        w, b = p["norm1_c"]
        msg = auto_layer_norm(att @ p["merge_c"], w, b, 1e-5)
        w, b = p["norm2"]
        ffn = auto_layer_norm(_gelu(mx.concatenate([mid, msg], -1) @ p["fc1"]) @ p["fc2"], w, b, 1e-5)
        return mid + ffn


# --- the U-Nets -------------------------------------------------------------------------------------------------------


class _ResBlock:
    """The U-Net's post-norm `ResBlock`: `skip(x) + silu(gn(conv(silu(gn(conv(x))))))`."""

    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype, cin: int, cout: int) -> None:
        groups = 8 if cout % 8 == 0 else 4
        self.conv1 = mf.conv(sd, f"{p}.in_layers.0", dtype)
        self.gn1 = _GroupNorm(sd, f"{p}.in_layers.1", dtype, groups)
        self.conv2 = mf.conv(sd, f"{p}.out_layers.0", dtype)
        self.gn2 = _GroupNorm(sd, f"{p}.out_layers.1", dtype, groups)
        self.skip = None if cin == cout else mf.conv(sd, f"{p}.skip_connection", dtype)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.gn1(self.conv1(x), "silu")
        return self.gn2(self.conv2(h), "silu", x if self.skip is None else self.skip(x), "post")


class _Attention:
    """The post-norm `AttentionBlock` (legacy head layout) over the views' merged tokens (`x + gn(proj(attn(qkv)))`)."""

    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype, c: int) -> None:
        self.heads, self.c = c // HEAD_CHANNELS, c
        heads, ch = self.heads, HEAD_CHANNELS

        def qkv_w() -> np.ndarray:  # the legacy rows (head, part, channel) -> q | k | v, each head-major
            w = mf.np64(sd[f"{p}.qkv.weight"])[:, :, 0].reshape(heads, 3, ch, c)
            return np.concatenate([w[:, j].reshape(c, c) for j in range(3)], 0).T

        def qkv_b() -> np.ndarray:
            b = mf.np64(sd[f"{p}.qkv.bias"]).reshape(heads, 3, ch)
            return np.concatenate([b[:, j].reshape(c) for j in range(3)])

        self.qkv_w = mf.put((c, 3 * c), dtype, qkv_w)
        self.qkv_b = mf.put((3 * c,), dtype, qkv_b)
        self.out_w = mf.put((c, c), dtype, lambda: mf.np64(sd[f"{p}.proj_out.weight"])[:, :, 0].T)
        self.out_b = mf.put((c,), dtype, lambda: mf.np64(sd[f"{p}.proj_out.bias"]))
        self.norm = _GroupNorm(sd, f"{p}.norm", dtype, 8 if c % 8 == 0 else 4)

    def __call__(self, x: mx.array) -> mx.array:
        n, h, w, c = x.shape
        t = n * h * w
        qkv = mx.addmm(self.qkv_b, x.reshape(t, c), self.qkv_w)
        q, k, v = (
            qkv[:, j * c : (j + 1) * c].reshape(1, t, self.heads, HEAD_CHANNELS).transpose(0, 2, 1, 3) for j in range(3)
        )
        a = attention(q, k, v, scale=HEAD_CHANNELS**-0.5).transpose(0, 2, 1, 3).reshape(t, c)
        out = mx.addmm(self.out_b, a, self.out_w).reshape(n, h, w, c)
        return self.norm(out, "", x, "post")


class _Down:
    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype) -> None:
        self.conv = mf.conv(sd, f"{p}.op", dtype, stride=2, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv(x)


class _Up:
    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype) -> None:
        self.conv = mf.conv(sd, f"{p}.conv", dtype)

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv(mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2))


class _UNet:
    """`UNetModel(num_res_blocks=1, postnorm, cross-view attention)` of equal channel counts."""

    def __init__(  # noqa: PLR0913, PLR0917 - the checkpoint prefix, dtype and the U-Net's shape
        self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype, c: int, attention_ds: tuple[int, ...], levels: int
    ) -> None:
        self.input: list[list[Any]] = [[mf.conv(sd, f"{p}.input_blocks.0.0", dtype)]]
        ds = 1
        for level in range(levels):
            n = len(self.input)
            layers: list[Any] = [_ResBlock(sd, f"{p}.input_blocks.{n}.0", dtype, c, c)]
            if ds in attention_ds:
                layers.append(_Attention(sd, f"{p}.input_blocks.{n}.1", dtype, c))
            self.input.append(layers)
            if level != levels - 1:
                self.input.append([_Down(sd, f"{p}.input_blocks.{len(self.input)}.0", dtype)])
                ds *= 2
        self.middle = [_ResBlock(sd, f"{p}.middle_block.{i}", dtype, c, c) for i in (0, 2)]
        self.output: list[list[Any]] = []
        for level in reversed(range(levels)):
            for i in range(2):
                n = len(self.output)
                q = f"{p}.output_blocks.{n}"
                layers = [_ResBlock(sd, f"{q}.0", dtype, 2 * c, c)]
                sub = 1
                if ds in attention_ds:
                    layers.append(_Attention(sd, f"{q}.1", dtype, c))
                    sub = 2
                if level and i == 1:
                    layers.append(_Up(sd, f"{q}.{sub}", dtype))
                    ds //= 2
                self.output.append(layers)
        self.out_conv = mf.conv(sd, f"{p}.out.0", dtype)
        self.out_norm = _GroupNorm(sd, f"{p}.out.1", dtype, 8 if c % 8 == 0 else 4)

    def __call__(self, x: mx.array) -> mx.array:
        skips: list[mx.array] = []
        for layers in self.input:
            for layer in layers:
                x = layer(x)
            skips.append(x)
        for layer in self.middle:
            x = layer(x)
        for layers in self.output:
            x = mx.concatenate([x, skips.pop()], axis=-1)
            for layer in layers:
                x = layer(x)
        return self.out_norm(self.out_conv(x), "silu")


# --- the network ------------------------------------------------------------------------------------------------------


_PAIR = 2  # the view count the plane sweep keeps as a constant (the usual input)

_SWEEP = metal_kernel(
    name="mvsplat_plane_sweep",
    input_names=["f", "a", "t", "depth"],
    output_names=["out"],
    source="""
        // one thread per (view, depth candidate, pixel): for each of the other views the pixel's point at the candidate
        // depth (`pix = A * depth + t`, float32), its bilinear taps (zeros outside) of that view's features and the
        // dot with this view's features, summed over the views. No sampling grid and no warped volume.
        uint pix = thread_position_in_grid.x, d = thread_position_in_grid.y, n = thread_position_in_grid.z;
        int H = f_shape[1], W = f_shape[2];  // not template values: those compile a kernel per image size
        uint P = H * W;
        if (pix >= P) return;
        // a template view count compiles a pipeline per count; two views stay constant
        const uint NV = PAIR ? 2 : f_shape[0];
        float dep = depth[n * D + d];
        const device vec<T, 4>* f4 = (const device vec<T, 4>*)f;
        const device vec<T, 4>* own = f4 + (size_t(n) * P + pix) * (C / 4);
        float total = 0.0f;
        for (uint i = 0; i < NV - 1; ++i) {
            size_t ai = (size_t(i) * NV + n) * 3;
            float px = a[ai * P + pix] * dep + t[ai];
            float py = a[(ai + 1) * P + pix] * dep + t[ai + 1];
            float pz = max(a[(ai + 2) * P + pix] * dep + t[ai + 2], 1e-3f);
            float ix = px / pz, iy = py / pz;
            float fx = floor(ix), fy = floor(iy);
            float ax = ix - fx, ay = iy - fy;
            int x0 = int(clamp(fx, -2.0f, float(W)));
            int y0 = int(clamp(fy, -2.0f, float(H)));
            size_t base = size_t((n + i + 1) % NV) * P;
            size_t off[4];
            float wt[4];
            for (int k = 0; k < 4; ++k) {
                int xx = x0 + (k & 1), yy = y0 + (k >> 1);
                bool ok = xx >= 0 && xx < W && yy >= 0 && yy < H;
                off[k] = ok ? (base + size_t(yy) * W + xx) * (C / 4) : 0;
                wt[k] = ok ? ((k >> 1) ? ay : 1.0f - ay) * ((k & 1) ? ax : 1.0f - ax) : 0.0f;
            }
            float acc = 0.0f;
            for (uint cv = 0; cv < C / 4; ++cv) {
                float4 s = float4(f4[off[0] + cv]) * wt[0] + float4(f4[off[1] + cv]) * wt[1]
                         + float4(f4[off[2] + cv]) * wt[2] + float4(f4[off[3] + cv]) * wt[3];
                acc += dot(float4(own[cv]), s);
            }
            total += acc;
        }
        out[(size_t(n) * D + d) * P + pix] = total * (rsqrt(float(C)) / float(NV - 1));
    """,
)  # fmt: skip


def _plane_sweep(feat: mx.array, a: mx.array, t: mx.array, depth: mx.array) -> mx.array:
    """The plane-sweep volume `[V, D, h, w]` (float32): the mean over the other views of `<f_v, warp f_u> / sqrt(C)`.

    `a` `[V - 1, V, 3, h * w]` and `t` `[V - 1, V, 3]` fold each pose's geometry (`pix = a * depth + t`), `depth`
    `[V, D]`; the sample of view `v` at offset `i` is taken from view `(v + i) % V`.
    """
    v, h, w, c = feat.shape
    d = depth.shape[1]
    return _SWEEP(
        inputs=[feat, a, t, depth],
        template=[("T", feat.dtype), ("C", c), ("D", d), ("PAIR", v == _PAIR)],
        grid=(h * w, d, v), threadgroup=(32, 8, 1), output_shapes=[(v, d, h, w)], output_dtypes=[mx.float32],
    )[0]  # fmt: skip


def _poses(k: np.ndarray, c2w: np.ndarray, h: int, w: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per view offset `i`: `A = k R inv(k) [x, y, 1]` `[V, 3, hw]` and `t' = k t` `[V, 3]` (float64 -> float32).

    `pix = k (R inv(k) x * depth + t)` of upstream's `correlation`, folded: `pix = A * depth + t'`.
    """
    v = k.shape[0]
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    grid = np.stack([xs, ys, np.ones_like(xs)]).reshape(3, h * w).astype(np.float64)
    inv = np.linalg.inv(c2w)
    k_inv = np.linalg.inv(k)
    out = []
    for i in range(1, v):
        pose = np.roll(inv, -i, 0) @ c2w  # [V, 4, 4]
        m = k @ pose[:, :3, :3] @ k_inv
        out.append(((m @ grid).astype(np.float32), (k @ pose[:, :3, 3:])[..., 0].astype(np.float32)))
    return out


class MlxMvsplat:
    """`model.Net.forward` of the encoder state dict `sd` in `dtype` (the name)."""

    def __init__(self, sd: Mapping[str, Any], dtype: str) -> None:
        """Convert the weights (or read them from the conversion cache)."""
        self.dtype = dt = mf.DTYPES[dtype]
        self.cnn = _Cnn(sd, "backbone.backbone", dt)
        self.transformer = _Transformer(sd, "backbone.transformer", dt)
        dp = "depth_predictor"
        self.corr_in = mf.conv(sd, f"{dp}.corr_refine_net.0", dt)
        self.corr_norm = _GroupNorm(sd, f"{dp}.corr_refine_net.1", dt, 8)
        self.corr_unet = _UNet(sd, f"{dp}.corr_refine_net.3", dt, 128, (4,), 3)
        self.corr_out = mf.conv(sd, f"{dp}.corr_refine_net.4", dt)
        self.residual = mf.conv(sd, f"{dp}.regressor_residual", dt)
        self.head1 = mf.conv(sd, f"{dp}.depth_head_lowres.0", dt)
        self.head2 = mf.conv(sd, f"{dp}.depth_head_lowres.2", dt)
        self.upsampler = mf.conv(sd, f"{dp}.upsampler.0", dt)
        self.proj = mf.conv(sd, f"{dp}.proj_feature", dt)
        self.refine_in = mf.conv(sd, f"{dp}.refine_unet.0", dt)
        self.refine_norm = _GroupNorm(sd, f"{dp}.refine_unet.1", dt, 4)
        self.refine_unet = _UNet(sd, f"{dp}.refine_unet.3", dt, 32, (16,), 5)
        self.gauss1 = mf.conv(sd, f"{dp}.to_gaussians.0", dt)
        self.gauss2 = mf.conv(sd, f"{dp}.to_gaussians.2", dt)
        self.disp1 = mf.conv(sd, f"{dp}.to_disparity.0", dt)
        self.disp2 = mf.conv(sd, f"{dp}.to_disparity.2", dt)

    def backbone(self, images: mx.array) -> tuple[mx.array, mx.array]:
        """NHWC float32 images in `[0, 1]` -> the transformer's and the CNN's features `[V, h / 4, w / 4, C]`."""
        mean, std = np.array(MEAN, np.float32), np.array(STD, np.float32)
        x = _normalize(images, mx.array(1 / std), mx.array(-mean / std)).astype(self.dtype)
        cnn = self.cnn(x)
        v, h, w, c = cnn.shape
        pos = mx.array(_position(h, w, SPLITS, c)).astype(self.dtype).reshape(1, h * w, c)
        feat = self.transformer(cnn.reshape(v, h * w, c) + pos, h, w)
        return feat.reshape(v, h, w, c), cnn

    def cost_volume(
        self, feat: mx.array, k_norm: np.ndarray, c2w: np.ndarray, near: np.ndarray, far: np.ndarray
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """The plane-sweep volume `[V, h, w, D]` (float32), the candidates' disparities `[V, D]` and the bounds."""
        _, h, w, _ = feat.shape
        k = k_norm.astype(np.float64)
        k[:, 0] *= w
        k[:, 1] *= h
        lo, hi = 1.0 / far.astype(np.float32), 1.0 / near.astype(np.float32)
        disp = lo[:, None] + np.linspace(0.0, 1.0, CANDIDATES, dtype=np.float32)[None] * (hi - lo)[:, None]
        depth = mx.array((1.0 / disp).astype(np.float32))
        poses = _poses(k, c2w.astype(np.float64), h, w)
        sweep = _plane_sweep(
            feat, mx.array(np.stack([p[0] for p in poses])), mx.array(np.stack([p[1] for p in poses])), depth
        )
        vol = sweep.transpose(0, 2, 3, 1)
        return vol, mx.array(disp), mx.array(lo), mx.array(hi)

    def __call__(
        self, images: mx.array, k_norm: np.ndarray, c2w: np.ndarray, near: np.ndarray, far: np.ndarray
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Depth `[V, H, W]`, the largest candidate probability `[V, H, W]`, opacity `[V, H, W]`, raw `[V, H, W, 84]`.

        `images` are NCHW float32 in `[0, 1]`; `k_norm` `[V, 3, 3]` the normalised intrinsics, `c2w` `[V, 4, 4]`,
        `near` and `far` `[V]` (host arrays: the geometry folds in float64).
        """
        mf.options(half_wino_f32=False)
        # float16 3x3 convs may pad into MLX's Winograd path (about 2x faster on the 163 / 168-channel Gaussian head)
        mg._HALF_WINO_PAD = True  # noqa: SLF001  # ty: ignore[unresolved-attribute] - sets the module attribute, as written
        x = images.transpose(0, 2, 3, 1)
        v, hh, ww, _ = x.shape
        feat, cnn = self.backbone(x)
        _, h, w, _ = feat.shape
        volume, disp, lo, hi = self.cost_volume(feat, k_norm, c2w, near, far)
        corr = mx.concatenate([volume.astype(self.dtype), feat], axis=-1)
        refined = self.corr_unet(self.corr_norm(self.corr_in(corr), "gelu"))
        corr = self.corr_out(refined) + self.residual(corr)
        logits = self.head2(_gelu(self.head1(corr)))
        pdf = mx.softmax(logits.astype(mx.float32), axis=-1)
        coarse = (disp[:, None, None, :] * pdf).sum(-1, keepdims=True)  # [V, h, w, 1]
        pdf_max = pdf.max(-1, keepdims=True)
        pdf_max = mx.repeat(mx.repeat(pdf_max, 4, axis=1), 4, axis=2)  # nearest x4
        ratios = ((h - 1) / (hh - 1), (w - 1) / (ww - 1))
        disps = ops.bilinear_nhwc(coarse, (hh, ww), ratios, align=True)
        up = self.upsampler(mx.concatenate([feat, cnn], axis=-1))
        up = _gelu(ops.bilinear_nhwc(up, (hh, ww), ratios, align=True))
        xi = x.astype(self.dtype)
        refine = mx.concatenate([xi, self.proj(up), disps.astype(self.dtype), pdf_max.astype(self.dtype)], axis=-1)
        refined = self.refine_unet(self.refine_norm(self.refine_in(refine), "gelu"))
        raws = []
        for i in range(v):  # a chunk of views at a time: bounds the 3x3 convs' transient
            sl = slice(i, i + 1)
            raws.append(self.gauss2(_gelu(self.gauss1(mx.concatenate([refined[sl], xi[sl], up[sl]], axis=-1)))))
            mx.eval(raws[-1])
        raw = raws[0] if len(raws) == 1 else mx.concatenate(raws, axis=0)
        delta = self.disp2(_gelu(self.disp1(refined))).astype(mx.float32)
        fine = mx.clip(disps + delta[..., :1], lo[:, None, None, None], hi[:, None, None, None])
        return 1.0 / fine[..., 0], pdf_max[..., 0], mx.sigmoid(delta[..., 1]), raw
