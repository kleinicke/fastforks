"""Sapiens2 on Apple MLX, hand-written: the ViT backbone and the transposed-convolution decode head, channels last.

The maths of `fastforks.segmentation.models.sapiens2.net` (the segmentation, pose and normal families share its
backbone). Every weight is read through `swin_sr.mlx_net.arr` / `derived`, so a warm load needs neither torch nor the
checkpoint (`mlx_port.recorded`).

- backbone: the 16 x 16 patch conv is one GEMM over the unfolded patches; the class + 8 storage tokens go in front. Each
  block: RMSNorm (`mx.fast.rms_norm`), one fused q / k / v GEMM (`[C, C + 2 kv hd]`), per-head RMSNorm of q and k, the
  2D RoPE in bfloat16 as upstream (`rope_tables`: tables computed with a bfloat16 rounding after every operation, the
  class / storage tokens pass through the same rotation with cos 1 / sin 0), MLX's fused grouped-query attention, the
  output GEMM with LayerScale folded in, and the SwiGLU as two GEMMs. Blocks are one compiled function (weights are
  its arguments) evaluated one in flight.
- `Head`: 4 x 4 stride-2 transposed convolutions as per-phase GEMMs and `InstanceNorm` + `SiLU` as one kernel (the
  segmentation and pose heads; shared with `segmentation.models.sapiens.mlx_net`), then the 1 x 1 convolutions as GEMMs.
"""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from fastforks._core.mlx import metal_kernel, mx
from fastforks.kernels.graph_mlx import ops
from fastforks.shared import mlx_port, mlx_vit
from fastforks.shared.swin_sr import mlx_net as swin

__all__ = ["SOURCES", "Backbone", "Head", "inorm_silu", "rope_tables", "transposed"]

RMS_EPS = 1e-6  # fixed: every Sapiens2 RMSNorm
IN_EPS = 1e-5  # fixed: torch InstanceNorm2d default
PATCH = 16  # fixed: patch size of every Sapiens2 ViT
EXTRA = 9  # fixed: class token + 8 storage tokens in front of the patch tokens
SOURCES = (Path(__file__), Path(mlx_vit.__file__), Path(swin.__file__))
PHASE_TAPS = ((3, 1), (2, 0))  # kernel index of the two taps of output phase r, by increasing input offset


def rope_tables(periods: mx.array, gh: int, gw: int) -> tuple[mx.array, mx.array]:
    """Upstream `RopePositionEmbedding` ("separate" coords) in bfloat16: `(sin, cos)` `[gh gw, head_dim]`.

    Each torch operation rounds its result to bfloat16, so each step here does: the same tables as torch's.
    """
    bf = mx.bfloat16

    def r(a: mx.array) -> mx.array:
        return a.astype(bf)

    ch = r(r(mx.arange(gh, dtype=mx.float32) + 0.5).astype(mx.float32) / gh)
    cw = r(r(mx.arange(gw, dtype=mx.float32) + 0.5).astype(mx.float32) / gw)
    yy, xx = mx.meshgrid(ch, cw, indexing="ij")
    coords = mx.stack([yy.reshape(-1), xx.reshape(-1)], axis=-1)  # [N, 2]
    coords = r(r(coords.astype(mx.float32) * 2.0).astype(mx.float32) - 1.0)
    scaled = r(coords.astype(mx.float32)[:, :, None] * mx.array(2 * math.pi, mx.float32))
    angles = r(scaled.astype(mx.float32) / r(periods).astype(mx.float32)[None, None, :])
    angles = mx.tile(angles.reshape(angles.shape[0], -1), (1, 2))
    a32 = angles.astype(mx.float32)
    return r(mx.sin(a32)), r(mx.cos(a32))


def _rotary(grid: tuple[int, int], periods: mx.array) -> tuple[mx.array, mx.array]:
    """`(sin, cos)` `[EXTRA + N, head_dim]` bfloat16 with identity rows (sin 0, cos 1) for the extra tokens."""
    sin, cos = rope_tables(periods, *grid)
    sin, cos = mlx_vit.rope_tables(cos, sin, EXTRA)[::-1]
    mx.eval(sin, cos)
    return sin, cos


def _block(w: dict[str, mx.array], x: mx.array, heads: int, sin: mx.array, cos: mx.array) -> mx.array:
    """One pre-norm block on tokens `[B, N, C]` (`w`: its parameters, see `Backbone`)."""
    b, n, c = x.shape
    hd = c // heads
    h = mx.fast.rms_norm(x, w["ln1"], RMS_EPS)
    qkv = mx.addmm(w["qkv.b"], h, w["qkv.w"])
    kv_width = (qkv.shape[-1] - c) // 2
    q, k, v = mx.split(qkv, [c, c + kv_width], axis=-1)
    q = mx.fast.rms_norm(q.reshape(b, n, heads, hd), w["q_norm"], RMS_EPS).transpose(0, 2, 1, 3)
    k = mx.fast.rms_norm(k.reshape(b, n, kv_width // hd, hd), w["k_norm"], RMS_EPS).transpose(0, 2, 1, 3)
    v = v.reshape(b, n, kv_width // hd, hd).transpose(0, 2, 1, 3)
    dtype = x.dtype
    q = mlx_vit.rotate(q.astype(mx.bfloat16), cos, sin).astype(dtype)
    k = mlx_vit.rotate(k.astype(mx.bfloat16), cos, sin).astype(dtype)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd**-0.5)
    x = x + mx.addmm(w["proj.b"], o.transpose(0, 2, 1, 3).reshape(b, n, c), w["proj.w"])
    h = mx.fast.rms_norm(x, w["ln2"], RMS_EPS)
    x1, x2 = mx.split(mx.addmm(w["w12.b"], h, w["w12.w"]), 2, axis=-1)
    return x + mx.addmm(w["w3.b"], x1 * mx.sigmoid(x1) * x2, w["w3.w"])


class Backbone:
    """`Sapiens2` with `out_type="featmap"`: normalised images `[B, 3, 16 gh, 16 gw]` -> maps `[B, gh, gw, C]`."""

    def __init__(self, bb: Any, dtype: mx.Dtype, grid: tuple[int, int]) -> None:
        """The arrays of the torch backbone `bb` (or its meta skeleton on a cache hit) in `dtype`."""
        self.dtype, self.grid = dtype, grid
        self.heads = bb.blocks[0].attn.heads
        dim = bb.ln1.weight.shape[0]
        self.dim = dim
        patch = bb.patch_embed.projection
        self.patch_w = swin.derived(
            (PATCH * PATCH * 3, dim),
            dtype,
            lambda: patch.weight.detach().double().numpy().transpose(2, 3, 1, 0).reshape(-1, dim),
        )
        self.patch_b = swin.arr(patch.bias, dtype)
        self.extra = swin.derived(
            (EXTRA, dim),
            dtype,
            lambda: np.concatenate(
                [bb.cls_token.detach().double().numpy()[0], bb.storage_tokens.detach().double().numpy()[0]]
            ),
        )
        periods = mlx_port.tensor(
            bb.rope_embed.periods, mx.float32, lambda: mx.array(bb.rope_embed.periods.float().numpy())
        )
        self.sin, self.cos = _rotary(grid, periods)
        self.weights = [self._layer(layer, dim) for layer in bb.blocks]
        self.norm = swin.arr(bb.ln1.weight, dtype)
        self.fn = mx.compile(lambda x, w, sin, cos: _block(w, x, self.heads, sin, cos))

    def _layer(self, layer: Any, dim: int) -> dict[str, mx.array]:
        """One block's parameters: q / k / v packed, LayerScale folded into the output projection."""
        dt, at, ffn = self.dtype, layer.attn, layer.ffn
        kv_width = at.wk.weight.shape[0]

        def _np(t: Any) -> np.ndarray:
            return t.detach().double().numpy()

        gamma = lambda: _np(at.gamma.weight)  # noqa: E731
        w = {
            "ln1": swin.arr(layer.ln1.weight, dt),
            "qkv.w": swin.derived(
                (dim, dim + 2 * kv_width),
                dt,
                lambda: np.concatenate([_np(at.wq.weight), _np(at.wk.weight), _np(at.wv.weight)]).T,
            ),
            "qkv.b": swin.derived(
                (dim + 2 * kv_width,), dt, lambda: np.concatenate([_np(at.wq.bias), _np(at.wk.bias), _np(at.wv.bias)])
            ),
            "q_norm": swin.arr(at.q_norm.weight, dt),
            "k_norm": swin.arr(at.k_norm.weight, dt),
            "proj.w": swin.derived((dim, dim), dt, lambda: _np(at.proj.weight).T * gamma()),
            "proj.b": swin.derived((dim,), dt, lambda: _np(at.proj.bias) * gamma()),
            "ln2": swin.arr(layer.ln2.weight, dt),
        }
        w["w12.w"], w["w12.b"] = swin.linear(ffn.w12, dt)
        w["w3.w"], w["w3.b"] = swin.linear(ffn.w3, dt)
        return w

    def __call__(self, x: mx.array) -> mx.array:
        """Normalised float32 images `[B, 3, H, W]` -> the feature maps `[B, gh, gw, C]` (evaluated)."""
        b = x.shape[0]
        gh, gw = self.grid
        t = mx.addmm(self.patch_b, mlx_vit.patches(x.astype(self.dtype), PATCH), self.patch_w)
        t = mx.concatenate([mx.broadcast_to(self.extra, (b, EXTRA, self.dim)), t], axis=1)
        prev = None
        for w in self.weights:
            t = self.fn(t, w, self.sin, self.cos)
            mx.async_eval(t)
            if prev is not None:
                mx.eval(prev)
            prev = t
        t = mx.fast.rms_norm(t[:, EXTRA:], self.norm, RMS_EPS).reshape(b, gh, gw, self.dim)
        mx.eval(t)
        return t


_NORM_SILU = metal_kernel(
    name="sapiens_norm_silu",
    input_names=["x", "a", "b"],
    output_names=["out"],
    source="""
        // silu(x * a[c] + b[c]) of a channels-last map, computed in float32 and rounded once
        uint i = thread_position_in_grid.x;
        uint c = i % C;
        float v = float(x[i]) * a[c] + b[c];
        out[i] = T(v / (1.0f + exp(-v)));
    """,
)


def inorm_silu(x: mx.array) -> mx.array:
    """InstanceNorm (no affine) + SiLU of one channels-last map `[..., C]`; float32 statistics and arithmetic."""
    c = x.shape[-1]
    x = mx.contiguous(x)
    mean, var = ops.channel_stats(x.reshape(-1, c))
    a = mx.rsqrt(var + IN_EPS)
    return _NORM_SILU(
        inputs=[x, a, -mean * a], template=[("T", x.dtype), ("C", c)], grid=(x.size, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[x.shape], output_dtypes=[x.dtype],
    )[0]  # fmt: skip


def transposed(x: mx.array, taps: list[list[mx.array]]) -> mx.array:
    """4 x 4 stride-2 padding-1 transposed convolution (no bias) of one map `[H, W, Cin]` -> `[2 H, 2 W, Cout]`.

    Each of the four output phases is a 2 x 2 convolution of the input, run as four accumulating GEMMs over row slices
    of the zero-padded map flattened to `[rows, Cin]` (a spatial shift is a row offset there, so no shifted copy
    exists), then the phases are interleaved. `taps[2 * rh + rw]`: the four `[Cin, Cout]` matrices of output phase
    `(rh, rw)`, input offsets in row-major order.
    """
    h, w, c = x.shape
    wp = w + 2
    flat = mx.pad(x, ((1, 2), (1, 1), (0, 0))).reshape(-1, c)  # one spare row: every slice below stays inside
    phases = []
    for rh in (0, 1):
        for rw in (0, 1):
            acc = None
            for i, m in enumerate(taps[2 * rh + rw]):
                off = (rh + i // 2) * wp + rw + i % 2
                rows = flat[off : off + h * wp]
                acc = rows @ m if acc is None else mx.addmm(acc, rows, m)
            phase = acc.reshape(h, wp, -1)[:, :w]  # ty: ignore[unresolved-attribute] - four taps: never None
            mx.eval(phase)  # the four products of a phase are freed before the next phase's are made
            phases.append(phase)
    y = mx.stack(phases).reshape(2, 2, h, w, -1)
    return y.transpose(2, 0, 3, 1, 4).reshape(2 * h, 2 * w, -1)


def phase_taps(deconv: Any, dtype: mx.Dtype) -> list[list[mx.array]]:
    """The `transposed` taps of a `ConvTranspose2d(Cin, Cout, 4, 2, 1, bias=False)`."""
    cin, cout = deconv.weight.shape[:2]

    def make() -> np.ndarray:
        w = deconv.weight.detach().double().numpy()  # [Cin, Cout, kh, kw]
        return np.stack(
            [
                np.stack([w[:, :, jh, jw] for jh in PHASE_TAPS[rh] for jw in PHASE_TAPS[rw]])
                for rh in (0, 1)
                for rw in (0, 1)
            ]
        )

    return _stack4(swin.derived((4, 4, cin, cout), dtype, make))


def _stack4(a: mx.array) -> list[list[mx.array]]:
    return [[a[p, i] for i in range(4)] for p in range(4)]


class Head:
    """Transposed convs + InstanceNorm + SiLU, 1 x 1 convs + InstanceNorm + SiLU, a final 1 x 1 conv."""

    def __init__(self, deconvs: list[Any], convs: list[Any], final: Any, dtype: mx.Dtype) -> None:
        """The layers of the torch head (or its meta skeleton) in `dtype`."""
        self.deconvs = [phase_taps(m, dtype) for m in deconvs]
        self.convs = [self._conv(m, dtype) for m in convs]  # their bias cancels in the InstanceNorm after them
        self.final = self._conv(final, dtype)
        self.final_bias = swin.arr(final.bias, dtype)

    @staticmethod
    def _conv(m: Any, dtype: mx.Dtype) -> mx.array:
        cout, cin = m.weight.shape[:2]
        return swin.derived((cin, cout), dtype, lambda: m.weight.detach().double().numpy()[:, :, 0, 0].T)

    def __call__(self, f: mx.array) -> mx.array:
        """One image's feature map `[gh, gw, C]` -> the head's output `[2^k gh, 2^k gw, K]` (lazy)."""
        for taps in self.deconvs:
            f = inorm_silu(transposed(f, taps))
            mx.eval(f)
        h, w, c = f.shape
        f = f.reshape(-1, c)
        for wm in self.convs:
            f = inorm_silu(f @ wm)
            mx.eval(f)
        return mx.addmm(self.final_bias, f, self.final).reshape(h, w, -1)
