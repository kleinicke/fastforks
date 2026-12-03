"""Video Depth Anything on Apple MLX, channels-last.

The Depth Anything V2 ViT and DPT head (`fastforks.shared.depth_anything_v2`) plus the four temporal modules of
`net.dpt_temporal.DPTHeadTemporal`: the encoder runs per frame, the head runs on the 32 frames of a window at once.

The maths of one window: the encoder's four layers `[32, h0 * w0, C]` -> the projected and resized maps -> the first
two temporal modules (on the 1/2 and 1/4 resolution maps, before their `layerN_rn` convolutions) -> the coarse fusion
blocks with the other two (before and after the third fusion block) -> per frame the two finest fusion blocks, the
output convolutions and the head's ReLU: float32 depth `[frames, 14 h0, 14 w0]`.

A temporal module (`motion_module.TemporalModule`): GroupNorm per frame, a linear projection, then per spatial
position a 32-token sequence over time through two pre-norm attention blocks (8 heads, no q / k / v bias, a sinusoidal
position added after the norm) and a GEGLU feed-forward block, the output projection and a residual connection.

Prepared once, at conversion (exact in real arithmetic, done in float64, stored float32): the encoder and head as the
Depth Anything V2 port (`mlx_net.prepare`), the q / k / v projections of a block as one matmul whose bias is the
position table through that matmul (the position is added after the norm, before the projections), linears as
`[in, out]`.

float16: weights and activations fp16 (LayerNorm / GroupNorm statistics and the attention's softmax in fp32 inside
MLX's kernels or written out), the 1-channel output convolution and what follows in fp32, as the torch fp16 runner.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import mlx as mlx_core
from fastforks._core.mlx import mx, sized_compile, tuning
from fastforks._core.np_checkpoint import f64
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.depth_anything_v2 import mlx_net as dav2
from fastforks.shared.depth_anything_v2.mlx_net import HOST, PATCH, head_params
from fastforks.shared.mlx_port import tap
from fastforks.shared.mlx_vit import dinov2_layers, dinov2_params, dinov2_table, gelu

if TYPE_CHECKING:
    from collections.abc import Callable


LAYOUT = "vda-v1"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
HEADS = {"vits": 6}
LAYERS = {"vits": (3, 6, 9, 12)}  # 1-based blocks of upstream's intermediate_layer_idx (2, 5, 8, 11)
TABLES = 8  # position tables kept (one per grid size, least recently used dropped)
FRAMES = 32  # the window: the temporal attention's sequence length and position table size
TEMPORAL_HEADS = 8
GROUPS = 32
GN_EPS = 1e-6
LN_EPS = 1e-5
DECODE_BATCH = 4  # the upstream head's decoder micro-batch
MODULES = 4
BLOCKS = 2  # attention blocks per temporal module
_MM = "head.motion_modules.{}.temporal_transformer."


def prepare(state: dict[str, Any]) -> dict[str, mx.array]:
    """Checkpoint tensors (upstream `VideoDepthAnything` names) -> the float32 arrays `forward` uses."""
    vit = {k.removeprefix("pretrained."): state.pop(k) for k in list(state) if k.startswith("pretrained.")}
    out = dinov2_params(vit, PATCH)
    out.update(head_params(state, src="head."))
    for m in range(MODULES):
        src = _MM.format(m)
        dst = f"mm{m}."

        def take(k: str, src: str = src) -> np.ndarray:
            return f64(state.pop(src + k))

        def put(k: str, v: np.ndarray, dst: str = dst) -> None:
            out[dst + k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

        put("norm.weight", take("norm.weight"))
        put("norm.bias", take("norm.bias"))
        put("proj_in.weight", take("proj_in.weight").T)
        put("proj_in.bias", take("proj_in.bias"))
        for a in range(BLOCKS):
            blk = f"transformer_blocks.0.attention_blocks.{a}."
            w = np.concatenate([take(blk + f"to_{n}.weight") for n in "qkv"]).T  # [C, 3 C]
            put(f"a{a}.qkv.weight", w)
            put(f"a{a}.qkv.bias", take(blk + "pos_encoder.pe")[0] @ w)  # [frames, 3 C]
            put(f"a{a}.out.weight", take(blk + "to_out.0.weight").T)
            put(f"a{a}.out.bias", take(blk + "to_out.0.bias"))
            put(f"a{a}.norm.weight", take(f"transformer_blocks.0.norms.{a}.weight"))
            put(f"a{a}.norm.bias", take(f"transformer_blocks.0.norms.{a}.bias"))
        put("ff_norm.weight", take("transformer_blocks.0.ff_norm.weight"))
        put("ff_norm.bias", take("transformer_blocks.0.ff_norm.bias"))
        put("ff1.weight", take("transformer_blocks.0.ff.net.0.proj.weight").T)
        put("ff1.bias", take("transformer_blocks.0.ff.net.0.proj.bias"))
        put("ff2.weight", take("transformer_blocks.0.ff.net.2.weight").T)
        put("ff2.bias", take("transformer_blocks.0.ff.net.2.bias"))
        put("proj_out.weight", take("proj_out.weight").T)
        put("proj_out.bias", take("proj_out.bias"))
    return out


def _group_norm(x: mx.array, weight: mx.array, bias: mx.array) -> mx.array:
    """`nn.GroupNorm(32, C, eps=1e-6)` of `[T, N, C]` tokens (statistics per frame and group, float32)."""
    t, n, c = x.shape
    y = x.astype(mx.float32).reshape(t, n, GROUPS, c // GROUPS)
    mean = mx.mean(y, axis=(1, 3), keepdims=True)
    var = mx.mean(mx.square(y - mean), axis=(1, 3), keepdims=True)
    y = ((y - mean) * mx.rsqrt(var + GN_EPS)).reshape(t, n, c)
    return (y * weight.astype(mx.float32) + bias.astype(mx.float32)).astype(x.dtype)


def _geglu(y: mx.array) -> mx.array:
    a, g = mx.split(y, 2, axis=-1)
    return a * gelu(g)


def _attention(p: dict[str, mx.array], k: str, h: mx.array) -> mx.array:
    """One pre-norm temporal attention block on `[S, 32, C]` (a sequence over the frames per position)."""
    s, t, c = h.shape
    d = c // TEMPORAL_HEADS
    x = auto_layer_norm(h, p[k + ".norm.weight"], p[k + ".norm.bias"], LN_EPS)
    qkv = mx.addmm(p[k + ".qkv.bias"], x, p[k + ".qkv.weight"])
    qkv = qkv.reshape(s, t, 3, TEMPORAL_HEADS, d).transpose(2, 0, 3, 1, 4)
    out = mlx_core.attention(qkv[0], qkv[1], qkv[2], scale=d**-0.5)
    out = out.transpose(0, 2, 1, 3).reshape(s, t, c)
    return h + mx.addmm(p[k + ".out.bias"], out, p[k + ".out.weight"])


def temporal(p: dict[str, mx.array], m: int, x: mx.array) -> mx.array:
    """`TemporalModule` `m` of a window's maps `[32, H, W, C]` (frames first): the refined maps."""
    t, hh, ww, c = x.shape
    k = f"mm{m}"
    h = _group_norm(x.reshape(t, hh * ww, c), p[k + ".norm.weight"], p[k + ".norm.bias"])
    h = mx.addmm(p[k + ".proj_in.bias"], h, p[k + ".proj_in.weight"]).transpose(1, 0, 2)  # [positions, frames, C]
    for a in range(BLOCKS):
        h = _attention(p, f"{k}.a{a}", h)
    y = auto_layer_norm(h, p[k + ".ff_norm.weight"], p[k + ".ff_norm.bias"], LN_EPS)
    g = _geglu(mx.addmm(p[k + ".ff1.bias"], y, p[k + ".ff1.weight"]))
    h = h + mx.addmm(p[k + ".ff2.bias"], g, p[k + ".ff2.weight"])
    h = mx.addmm(p[k + ".proj_out.bias"], h, p[k + ".proj_out.weight"])
    return x + h.transpose(1, 0, 2).reshape(t, hh, ww, c)


def front(p: dict[str, mx.array], feats: list[mx.array], h0: int, w0: int, up: dav2.Resize) -> tuple[mx.array, ...]:
    """Normed patch tokens `[32, h0 * w0, K]` of the four layers -> `(path, mid, low)` for the per-frame decoder.

    `path`: the third fusion block's output after the last temporal module (1/2 of the final resolution), `mid` /
    `low`: the `layer2_rn` / `layer1_rn` maps.
    """
    b = feats[0].shape[0]
    maps: list[mx.array] = []
    for i, t in enumerate(feats):
        y = mx.addmm(p[f"head.proj{i}.bias"], t, p[f"head.proj{i}.weight"])
        if i < len(dav2.SHUFFLE):
            k = dav2.SHUFFLE[i]
            y = y.reshape(b, h0, w0, k, k, -1).transpose(0, 1, 3, 2, 4, 5).reshape(b, h0 * k, w0 * k, -1)
        else:
            y = y.reshape(b, h0, w0, -1)
        if i == len(feats) - 1:
            y = dav2._conv(p, "head.down", y, stride=2)  # noqa: SLF001 - the shared head's convolution
        if i >= len(feats) - 2:  # the two coarse maps pass a temporal module before their `layerN_rn`
            y = temporal(p, i - 2, y)
        maps.append(dav2._conv(p, f"head.rn{i}", y))  # noqa: SLF001
    size = [(a.shape[1], a.shape[2]) for a in maps]
    x = dav2._fuse(p, "head.fuse3", maps[3], None, size[2], up)  # noqa: SLF001
    x = temporal(p, 2, x)
    x = dav2._fuse(p, "head.fuse2", x, maps[2], size[1], up)  # noqa: SLF001
    return temporal(p, 3, x), maps[1], maps[0]


def decode(  # noqa: PLR0913, PLR0917 - the decoder's pieces
    p: dict[str, mx.array], path: mx.array, mid: mx.array, low: mx.array, h0: int, w0: int, up: dav2.Resize
) -> mx.array:
    """`front`'s maps of some frames -> float32 depth `[frames, 14 h0, 14 w0]` (after the head's ReLU)."""
    x = dav2._fuse(p, "head.fuse1", path, mid, (low.shape[1], low.shape[2]), up)  # noqa: SLF001
    x = tap("refinenet2", x)
    x = dav2._fuse(p, "head.fuse0", x, low, (2 * low.shape[1], 2 * low.shape[2]), up)  # noqa: SLF001
    x = up(tap("output_conv1", dav2._conv(p, "head.out1", x)), h0 * PATCH, w0 * PATCH)  # noqa: SLF001
    x = mx.maximum(dav2._conv(p, "head.out2", x), 0).astype(mx.float32)  # noqa: SLF001
    return mx.maximum((x @ p["head.out3.weight"] + p["head.out3.bias"])[..., 0], 0)


class Engine:
    """The MLX network of one loaded model: converted weights, position tables and the compiled stages."""

    def __init__(self, p32: dict[str, mx.array], arch: str, dtype: str, up: dav2.Resize = dav2.resize) -> None:
        """Cast the float32 parameters of `prepare` (`p32`, emptied) to the run dtype; `up`: the head's resize."""
        self.dtype = getattr(mx, dtype)
        host = {k: np.array(p32.pop(k)) for k in HOST}
        self.pos, self.cls, self.bias = host["pos.grid"], host["pos.cls"], host["patch.bias"]  # fp32, as upstream
        self.p = {k: v if dav2.fp32(k) else v.astype(self.dtype) for k, v in p32.items()}
        p32.clear()
        mx.eval(self.p)

        def enc(x: mx.array, table: mx.array) -> list[mx.array]:
            return [t[:, 1:] for t in dinov2_layers(self.p, HEADS[arch], x, table, LAYERS[arch])]

        def fro(feats: list[mx.array], h0: int, w0: int) -> tuple[mx.array, ...]:
            return front(self.p, feats, h0, w0, up)

        def dec(path: mx.array, mid: mx.array, low: mx.array, h0: int, w0: int) -> mx.array:
            return decode(self.p, path, mid, low, h0, w0, up)

        compile_steps = tuning().compile_steps
        self._enc: Callable[..., list[mx.array]] = sized_compile(enc) if compile_steps else enc
        self._front: Callable[..., tuple[mx.array, ...]] = sized_compile(fro) if compile_steps else fro
        self._dec: Callable[..., mx.array] = sized_compile(dec) if compile_steps else dec
        self.tables: OrderedDict[tuple[int, int], mx.array] = OrderedDict()

    def table(self, h0: int, w0: int) -> mx.array:
        """`[1 + h0 * w0, C]` in the run dtype (row 0: class token, the rest: positions + patch bias)."""
        key = (h0, w0)
        if key not in self.tables:
            table = mx.array(dinov2_table(self.cls, self.pos, self.bias, h0, w0)).astype(self.dtype)
            mx.eval(table)
            self.tables[key] = table
            while len(self.tables) > TABLES:
                self.tables.popitem(last=False)
        self.tables.move_to_end(key)
        return self.tables[key]

    def encode(self, x: mx.array) -> list[mx.array]:
        """Normalised frames `[n, 3, h, w]` -> the four layers' patch tokens `[n, h0 * w0, K]` (lazy)."""
        return self._enc(x, self.table(x.shape[2] // PATCH, x.shape[3] // PATCH))

    def window(self, feats: list[mx.array], h0: int, w0: int, valid: int) -> mx.array:
        """The four layers' tokens of a window's 32 frames -> float32 depth `[valid, 14 h0, 14 w0]` (lazy)."""
        path, mid, low = self._front(feats, h0, w0)
        parts = [
            self._dec(path[s : s + DECODE_BATCH], mid[s : s + DECODE_BATCH], low[s : s + DECODE_BATCH], h0, w0)
            for s in range(0, valid, DECODE_BATCH)
        ]
        out = parts[0] if len(parts) == 1 else mx.concatenate(parts)
        return out[:valid]
