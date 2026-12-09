"""InSPyReNet on Apple MLX, hand-written: NHWC, the run dtype.

`InSPyReNet.forward_inspyre` (the finest saliency map `d0`, as logits) on one normalised `[1, S, S, 3]` image:

- the Swin-B encoder (`shared.mlx_swin_net.Encoder`, the patch embedding as the first of five maps);
- the five `PAA_e` context modules: the four 1 x 1 convs that read the same map (the plain branch, the three kernels'
  `conv0`, the residual) as one conv, each `SelfAttention` pair (`Hattn(x) + Wattn(x)`, their query / key / value convs
  one 1 x 1 conv) as two small matrix products: upstream views the NCHW query / key / value as `[-1, axis]` rows (a
  reinterpretation of the memory, not an attention along one image axis), which on the square maps of the runner is
  `Q^T K` over (row, channel) and `A V` per row in NHWC, without a transpose of the large value map;
- the `PAA_d` decoder, the three `SICA` modules and the Laplacian pyramid's `reconstruct`: the zero-inserted 2x
  expansion with a reflect-padded 7 x 7 Gaussian is two polyphase 1D filters per axis;
- `SICA`: the context vector (the class probabilities times the features, summed over all positions: 156 049 on the
  golden image, outside float16) and the key / value convs on it run in float32, as upstream's float16 path does. The
  large stages (`attention1` at 1/2 and `attention0` at full size) are row strips: a pass for the context vector, then
  the query convs, the attention over the five context tokens and the output convs of each strip with a halo of the
  five rows those convs reach, each a step; the 2x upsampled input rows of a strip are made from the source rows only.
"""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.shared import mlx_rsu, mlx_swin_net
from fastforks.shared.cspnext import mlx_net as csp

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    Layer = Callable[[mx.array], mx.array]

LAYOUT = "inspyrenet-v1"
SOURCES = (
    Path(__file__),
    Path(__file__).parent / "net" / "inspyrenet.py",
    Path(__file__).parent / "net" / "modules" / "layers.py",
    Path(mlx_rsu.__file__),
    *mlx_swin_net.SOURCES,
)
STRIP_BYTES = 64 << 20  # the activations of one SICA strip (activation dtype), halo included
HALO = 5  # rows the SICA output convs reach: two query 3 x 3, then `conv_out1`, `conv_out2`, `conv_out3`

_np, _arr = mlx_swin_net.np64, mlx_swin_net.arr
_G = np.exp(-((np.arange(7) - 3.0) ** 2) / 2)  # `cv2.getGaussianKernel(7, 1)`, unnormalised
_GAUSS = [float(g) * 2 for g in _G / _G.sum()]


def _fold(m: Any) -> tuple[np.ndarray, np.ndarray]:
    """A vendored `Conv2d` block (conv + optional eval BatchNorm) as an OIHW weight and a bias (float64)."""
    conv, bn = m.conv, m.bn
    w = _np(conv.weight)
    b = np.zeros(w.shape[0]) if conv.bias is None else _np(conv.bias)
    if bn is not None:
        s = _np(bn.weight) / np.sqrt(_np(bn.running_var) + bn.eps)
        w, b = w * s[:, None, None, None], _np(bn.bias) + (b - _np(bn.running_mean)) * s
    return w, b


def _conv(m: Any, dtype: mx.Dtype) -> Layer:
    """A `Conv2d` block (BatchNorm folded) on NHWC."""
    return mlx_rsu.conv(m.conv, m.bn, dtype)


def _fused(blocks: Sequence[Any], dtype: mx.Dtype) -> Layer:
    """1 x 1 `Conv2d` blocks that read the same map as one conv whose outputs are theirs in a row."""
    i = int(blocks[0].conv.weight.shape[1])
    o = sum(int(b.conv.weight.shape[0]) for b in blocks)

    def folded() -> tuple[np.ndarray, np.ndarray]:
        parts = [_fold(b) for b in blocks]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    return mlx_rsu.conv_of((o, i, 1, 1), folded, dtype)


def _relu(f: Layer) -> Layer:
    return lambda x: mx.maximum(f(x), 0)


def _linear32(m: Any) -> tuple[mx.array, mx.array]:
    """A 1 x 1 `Conv2d` block as a float32 (`[in, out]` weight, bias): a SICA key / value conv (huge BN statistics)."""
    o, i = (int(d) for d in m.conv.weight.shape[:2])
    return (
        _arr((i, o), mx.float32, lambda: _fold(m)[0].reshape(o, i).T),
        _arr((o,), mx.float32, lambda: _fold(m)[1]),
    )


class _Attention:
    """`SelfAttention(x)` of the height and of the width mode, summed: `gamma_h * A_h(x) + gamma_w * A_w(x) + 2 x`.

    Upstream `.view(batch, -1, axis)`s the NCHW maps: on a square map (the only one the runner makes) every mode reads
    the memory as rows `(channel, y)` of `x` columns, so `attention[i, k] = sum_{c, y} q[y, i, c] k[y, k, c]` and
    `out[y, i, c] = sum_k attention[i, k] v[y, k, c]`.
    """

    def __init__(self, h: Any, w: Any, dtype: mx.Dtype) -> None:
        self.dtype = dtype
        self.c8 = int(h.query_conv.conv.weight.shape[0])
        self.c = int(h.value_conv.conv.weight.shape[0])
        self.proj = _fused([h.query_conv, h.key_conv, h.value_conv, w.query_conv, w.key_conv, w.value_conv], dtype)
        # repeated over the channels: `mx.compile` writes a captured size-1 array into the fused kernel's source (one
        # Metal library per gamma, each about 0.25 s of a first-ever call); longer arrays are kernel inputs
        self.gamma = [
            mx.contiguous(mx.broadcast_to(_arr((1,), dtype, lambda a=a: _np(a.gamma)), (self.c,))) for a in (h, w)
        ]
        mx.eval(self.gamma)

    def _one(self, qkv: mx.array, gamma: mx.array) -> mx.array:
        _, h, w, _ = qkv.shape
        c8 = self.c8
        if h != w:
            msg = f"InSPyReNet's SelfAttention is written for square maps, got {h} x {w}"
            raise ValueError(msg)
        q = qkv[0, :, :, :c8].astype(mx.float32).transpose(1, 0, 2).reshape(w, h * c8)
        k = qkv[0, :, :, c8 : 2 * c8].astype(mx.float32).transpose(1, 0, 2).reshape(w, h * c8)
        attn = mx.softmax(q @ k.T, axis=-1).astype(self.dtype)
        return gamma * mx.matmul(attn, qkv[0, :, :, 2 * c8 :])[None]

    def __call__(self, x: mx.array) -> mx.array:
        qkv = self.proj(x)
        step = 2 * self.c8 + self.c
        return self._one(qkv[..., :step], self.gamma[0]) + self._one(qkv[..., step:], self.gamma[1]) + 2 * x


class _Kernel:
    """`PAA_kernel` after its `conv0`: `conv3(Hattn(x) + Wattn(x))` of `conv2(conv1(x))`."""

    def __init__(self, m: Any, dtype: mx.Dtype) -> None:
        self.conv1, self.conv2, self.conv3 = (_conv(getattr(m, f"conv{i}"), dtype) for i in (1, 2, 3))
        self.attn = _Attention(m.Hattn, m.Wattn, dtype)

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv3(self.attn(self.conv2(self.conv1(x))))


class _Context:
    """`PAA_e`: `[1, h, w, C]` -> `[1, h, w, depth]`."""

    def __init__(self, m: Any, dtype: mx.Dtype) -> None:
        self.depth = int(m.branch0.conv.weight.shape[0])
        branches = (m.branch1, m.branch2, m.branch3)
        # the plain branch, the kernels' `conv0` and the residual all read the input
        self.first = _fused([m.branch0, *(b.conv0 for b in branches), m.conv_res], dtype)
        self.kernels = [_Kernel(b, dtype) for b in branches]
        self.cat = _conv(m.conv_cat, dtype)

    def __call__(self, x: mx.array) -> mx.array:
        d = self.depth
        y = self.first(x)
        parts = [y[..., :d]] + [k(y[..., (i + 1) * d : (i + 2) * d]) for i, k in enumerate(self.kernels)]
        return mx.maximum(self.cat(mx.concatenate(parts, axis=-1)) + y[..., 4 * d :], 0)


class _Decoder:
    """`PAA_d(fs)`: the maps `[x3, x4, x5]` -> (`fx` `[1, h, w, depth]`, the saliency logits `[1, h, w, 1]`)."""

    def __init__(self, m: Any, dtype: mx.Dtype) -> None:
        self.convs = [_conv(getattr(m, f"conv{i}"), dtype) for i in range(1, 6)]
        self.attn = _Attention(m.Hattn, m.Wattn, dtype)

    def __call__(self, x3: mx.array, x4: mx.array, x5: mx.array) -> tuple[mx.array, mx.array]:
        hw = x3.shape[1:3]
        fx = mx.concatenate(
            [mlx_rsu.up_like(x5, hw, align=True), mlx_rsu.up_like(x4, hw, align=True), x3], axis=-1
        )  # `torch.cat(fs[::-1])`
        fx = self.convs[0](fx)
        fx = self.convs[1](self.attn(fx))
        fx = self.convs[3](self.convs[2](fx))
        return fx, self.convs[4](fx)


def _step(m: Callable[..., Any]) -> Callable[..., Any]:
    """A module (callable object) as a pipelined step."""
    return csp.stepped(m)


def _up2_rows(x: mx.array, a: int, b: int) -> mx.array:
    """Rows `[a, b)` of the 2x bilinear upsampling (half-pixel centres) of NHWC `x`, from the source rows they read."""
    h, w = x.shape[1:3]
    lo, hi = max(0, a // 2 - 1), min(h, (b - 1) // 2 + 2)
    y = mlx_rsu.up_like(x[:, lo:hi], (2 * (hi - lo), 2 * w))
    return y[:, a - 2 * lo : b - 2 * lo]


class _Sica:
    """`SICA(x, smap, lmap)` -> (the refined features `[1, h, w, depth]`, the logits `[1, h, w, 1]`).

    The input map is the channel concatenation of the `sources`, each 2x upsampled where `ups` says so: its rows (a
    strip) are made from the source rows they read, its channels (the context vector) from the source channels.
    """

    def __init__(self, m: Any, dtype: mx.Dtype, ups: Sequence[bool], *, features: bool = True) -> None:
        self.dtype, self.ups, self.features = dtype, tuple(ups), features
        self.ctx, self.depth, self.lmap = int(m.ctx), int(m.depth), bool(m.lmap_in)
        self.c_in = int(m.conv_query[0].conv.weight.shape[1])
        self.query = [_relu(_conv(c, dtype)) for c in m.conv_query]
        self.out1, self.out2, self.out3 = (_relu(_conv(getattr(m, f"conv_out{i}"), dtype)) for i in (1, 2, 3))
        self.out4 = _conv(m.conv_out4, dtype)
        self.key = [_linear32(c) for c in m.conv_key]
        self.value = [_linear32(c) for c in m.conv_value]
        self.thr = _arr((1,), mx.float32, lambda: _np(m.threshold))
        self.lthr = _arr((1,), mx.float32, lambda: _np(m.lthreshold)) if self.lmap else None
        self.prob_step = csp.stepped(self._prob)
        self.ctx_step = csp.stepped(self._ctx_part)
        self.main_step = csp.stepped(self._main)

    def rows(self, sources: Sequence[mx.array], a: int, b: int) -> mx.array:
        """Rows `[a, b)` of the input map `[1, b - a, w, C]`."""
        parts = [_up2_rows(s, a, b) if up else s[:, a:b] for s, up in zip(sources, self.ups, strict=True)]
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)

    def chans(self, sources: Sequence[mx.array], hw: tuple[int, int], c0: int, c1: int) -> mx.array:
        """Channels `[c0, c1)` of the input map `[1, h, w, c1 - c0]`."""
        parts, offset = [], 0
        for s, up in zip(sources, self.ups, strict=True):
            n = int(s.shape[-1])
            lo, hi = max(c0, offset), min(c1, offset + n)
            if lo < hi:
                t = s[..., lo - offset : hi - offset]
                parts.append(mlx_rsu.up_like(t, hw) if up else t)
            offset += n
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)

    def _prob(
        self,
        smap: mx.array,
        lmap: mx.array | None,
        hw: tuple[int, int],
        thr: mx.array,
        lthr: mx.array | None,
    ) -> mx.array:
        """The class probabilities `[ctx, h * w]` (float32): foreground, background, confusion (, then of `lmap`).

        The thresholds are arguments, not captured: the three modules share the Metal libraries.
        """
        p = mx.sigmoid(mlx_rsu.up_like(smap, hw)) - thr
        prob = [mx.clip(p, 0, 1), mx.clip(-p, 0, 1), thr - mx.abs(p)]
        if lthr is not None and lmap is not None:
            lp = mx.sigmoid(mlx_rsu.up_like(lmap, hw)) - lthr
            prob += [mx.clip(lp, 0, 1), mx.clip(-lp, 0, 1)]
        return mx.concatenate(prob, axis=-1).reshape(-1, self.ctx).T

    def _ctx_part(self, sources: Sequence[mx.array], prob: mx.array, hw: tuple[int, int], c0: int, c1: int) -> mx.array:
        """The context vector's share of the channels `[c0, c1)`: `prob @ F` `[ctx, C]`, float32.

        Upstream views the channels-first map as `F = x.view(h * w, C)`: the memory reinterpreted, not transposed, so
        row `r` of `F` is `C` consecutive positions of one channel, and a channel is `h * w / C` rows of it.
        """
        c, n = self.c_in, hw[0] * hw[1]
        x = self.chans(sources, hw, c0, c1)[0].astype(mx.float32).transpose(2, 0, 1)
        rows = n // c
        return mx.matmul(prob[:, c0 * rows : c1 * rows], x.reshape((c1 - c0) * rows, c))

    def _kv(self, context: mx.array) -> tuple[mx.array, mx.array]:
        """The key and value convs (1 x 1, ReLU) on the context tokens `[ctx, C]`, float32 -> the run dtype."""
        out = []
        for (w1, b1), (w2, b2) in (self.key, self.value):
            out.append(mx.maximum(mx.maximum(context @ w1 + b1, 0) @ w2 + b2, 0).astype(self.dtype))
        return out[0], out[1]

    def _main(  # noqa: PLR0913, PLR0917 - the strip's inputs
        self, sources: Sequence[mx.array], key: mx.array, value: mx.array, a: int, b: int, crop: tuple[int, int]
    ) -> tuple[mx.array, ...]:
        """Rows `[a, b)` through the query convs, the attention over the context tokens and the output convs."""
        x = self.rows(sources, a, b)
        q = self.query[1](self.query[0](x))
        _, h, w, d = q.shape
        sim = mx.softmax((self.depth**-0.5 * (q.reshape(-1, d) @ key.T)).astype(mx.float32), axis=-1)
        context = (sim.astype(self.dtype) @ value).reshape(1, h, w, d)
        f = self.out3(self.out2(mx.concatenate([x, self.out1(context)], axis=-1)))
        out = self.out4(f).astype(mx.float32)
        lo, hi = crop
        return (f[:, lo:hi], out[:, lo:hi]) if self.features else (out[:, lo:hi],)

    def strip_rows(self, w: int) -> int:
        """Core rows per strip: a strip of `rows + 2 HALO` rows holds about `STRIP_BYTES` of activations."""
        chans = 4 * self.depth + 2 * self.c_in + self.depth  # input, query convs, context, concatenation, outputs
        return max(8, STRIP_BYTES // (w * chans * self.dtype.size) - 2 * HALO)

    def __call__(
        self, sources: Sequence[mx.array], hw: tuple[int, int], smap: mx.array, lmap: mx.array | None
    ) -> tuple[mx.array, ...]:
        """The module on `hw`-sized inputs made from `sources`; `smap` (and `lmap`) are the coarser logit maps."""
        h, w = hw
        step = self.strip_rows(w)
        if (h * w) % self.c_in:
            msg = f"InSPyReNet's SICA needs a map of a multiple of {self.c_in} positions, got {h} x {w}"
            raise ValueError(msg)
        prob = self.prob_step(smap, lmap, hw, self.thr, self.lthr)
        group = max(1, min(self.c_in, STRIP_BYTES // (4 * h * w)))  # channels per context step
        context = 0.0
        for c0 in range(0, self.c_in, group):
            context = context + self.ctx_step(sources, prob, hw, c0, min(self.c_in, c0 + group))
        del prob
        key, value = self._kv(context)
        outs: list[tuple[mx.array, ...]] = []
        for start in range(0, h, step):
            stop = min(h, start + step)
            a, b = max(0, start - HALO), min(h, stop + HALO)
            outs.append(self.main_step(sources, key, value, a, b, (start - a, stop - a)))
        if len(outs) == 1:
            return outs[0]
        return tuple(mx.concatenate([o[i] for o in outs], axis=1) for i in range(len(outs[0])))


def _taps(xp: mx.array, n: int, axis: int, ks: Sequence[int]) -> mx.array:
    """`sum_i g[k_i] xp[i : i + n]` along `axis`."""
    out = 0.0
    for i, k in enumerate(ks):
        idx = [slice(None)] * xp.ndim
        idx[axis] = slice(i, i + n)
        out = out + _GAUSS[k] * xp[tuple(idx)]
    return out


def _expand_axis(x: mx.array, axis: int) -> mx.array:
    """One axis of `ImagePyramid.expand`: 2x zero insertion, reflect pad 3, the 1D Gaussian * 2, as two phases.

    The kernel reads only the even (original) samples: the even outputs taps `g1 g3 g5` of `x[p - 1 .. p + 1]`, the odd
    ones `g0 g2 g4 g6` of `x[p - 1 .. p + 2]`; the reflection of the zero-inserted image (mirror at its first sample
    and between its last two) is `x[-1] = x[1]` below and `x[n] = x[n - 1]`, `x[n + 1] = x[n - 2]` above.
    """
    n = x.shape[axis]

    def sl(a: int, b: int) -> mx.array:
        idx = [slice(None)] * x.ndim
        idx[axis] = slice(a, b)
        return x[tuple(idx)]

    xp = mx.concatenate([sl(1, 2), x, sl(n - 1, n), sl(n - 2, n - 1)], axis=axis)
    even, odd = _taps(xp, n, axis, (1, 3, 5)), _taps(xp, n, axis, (0, 2, 4, 6))
    both = mx.stack([even, odd], axis=axis + 1)
    shape = list(x.shape)
    shape[axis] = 2 * n
    return both.reshape(shape)


def _reconstruct(x: mx.array, laplacian: mx.array) -> mx.array:
    """`ImagePyramid.reconstruct`: `expand(x)` plus the Laplacian map (bilinear to it, align_corners=True)."""
    e = _expand_axis(_expand_axis(x[0, :, :, 0], 1), 0)[None, :, :, None]
    return e + mlx_rsu.up_like(laplacian, e.shape[1:3], align=True)


class Network:
    """`forward_inspyre`: a normalised `[1, S, S, 3]` float32 image -> the logits `d0` `[1, S, S, 1]` float32."""

    def __init__(self, net: Any, dtype: str) -> None:
        """The arrays of `net` (float32, or the meta skeleton on a cache hit) in `dtype`."""
        dt = self.dtype = getattr(mx, dtype)
        self.bb = mlx_swin_net.Encoder(net.backbone, dt, embedding=True)
        self.context = [_step(_Context(getattr(net, f"context{i}"), dt)) for i in range(1, 6)]
        self.decoder = _step(_Decoder(net.decoder, dt))
        # the inputs of the three SICA modules: [x2, f3] (1/4), [x1, f2] (1/2), [f1] (full size)
        self.sica2 = _Sica(net.attention2, dt, (False, True))
        self.sica1 = _Sica(net.attention1, dt, (True, True))
        self.sica0 = _Sica(net.attention0, dt, (True,), features=False)
        self.recon = csp.stepped(_reconstruct)

    def forward(self, x: mx.array) -> mx.array:
        """The logits of the image, step by step."""
        feats = self.bb(x.astype(self.dtype))
        x1, x2, x3, x4, x5 = (step(f) for step, f in zip(self.context, feats, strict=True))
        del feats
        f3, d3 = self.decoder(x3, x4, x5)
        del x3, x4, x5
        hw = x2.shape[1:3]
        f2, p2 = self.sica2([x2, f3], hw, d3, None)
        del x2, f3
        d2 = self.recon(d3, p2)
        hw = (2 * hw[0], 2 * hw[1])
        f1, p1 = self.sica1([x1, f2], hw, d2, p2)
        del x1, f2
        d1 = self.recon(d2, p1)
        hw = (2 * hw[0], 2 * hw[1])
        (p0,) = self.sica0([f1], hw, d1, p1)
        del f1
        return self.recon(d1, p0)

    def __call__(self, x: mx.array) -> mx.array:
        """`forward` with its steps, evaluated."""
        mlx_rsu.options()
        y = csp.steps(self.forward, x)
        mx.eval(y)
        return y


def network(net: Any, dtype: str) -> Network:
    """The MLX network of an `InSPyReNet_SwinB` (float32 or meta skeleton) in `dtype`."""
    return Network(net, dtype)
