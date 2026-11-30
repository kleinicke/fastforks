"""ZipDepth on Apple MLX, channels last, written for the fused network (`net.fuse`: one convolution per RepVGG block).

Grouped 1x1 projections are dense block-diagonal GEMMs, and the decoder's coarse projection runs before the bilinear
upsampling (a 1x1 convolution and a bilinear resize commute), at a quarter of the positions. Batch norms that follow a
sum of two convolutions fold into both. The global-context softmax, the strip-pooling gate and the convex x2 upsampling
are written out; all of it runs in one `mx.compile`d function per input size.
"""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.kernels.graph_mlx import ops
from fastforks.shared import mlx_conv
from fastforks.shared.mlx_graph import conv1x1, conv1x1_ok
from fastforks.shared.swin_sr import mlx_net as swin

from . import net as tnet

if TYPE_CHECKING:
    from collections.abc import Callable

LAYOUT = "zipdepth-v1"
SOURCES = (Path(__file__), Path(tnet.__file__))
_CROSS = 0.3  # the weight of the exchange between the two coarsest scales


def _dense(m: Any) -> np.ndarray:
    """A (grouped) 1x1 convolution as the `[in, out]` matrix of its block-diagonal weight."""
    w = m.weight.detach().double().numpy()[:, :, 0, 0]
    o, ig = w.shape
    g = m.groups
    og = o // g
    out = np.zeros((ig * g, o))
    for k in range(g):
        out[k * ig : (k + 1) * ig, k * og : (k + 1) * og] = w[k * og : (k + 1) * og].T
    return out


def _bn(bn: Any) -> tuple[np.ndarray, np.ndarray]:
    """An eval batch norm as (scale, shift) (float64)."""
    s = bn.weight.detach().double().numpy() / np.sqrt(bn.running_var.detach().double().numpy() + bn.eps)
    return s, bn.bias.detach().double().numpy() - bn.running_mean.detach().double().numpy() * s


def _matrix(m: Any, dtype: mx.Dtype, scale: float | Callable[[], np.ndarray] = 1.0) -> mx.array:
    """The `[in, out]` GEMM matrix of a (grouped) 1x1 convolution (`scale`: a factor, or per-output factors)."""
    shape = (m.in_channels, m.out_channels)
    return swin.derived(shape, dtype, lambda: _dense(m) * (scale() if callable(scale) else scale))


def _relu(x: mx.array) -> mx.array:
    return mx.maximum(x, 0)


def _conv(m: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """A torch `Conv2d` (with or without bias) on NHWC maps, no activation."""
    o, ig, kh, kw = m.weight.shape
    bias = swin.arr(m.bias, dtype) if m.bias is not None else None
    stride, pad, dil, groups = tuple(m.stride), tuple(m.padding), tuple(m.dilation), m.groups
    if (kh, kw) == (1, 1) and groups == 1 and conv1x1_ok(ig, o, 0, (1, 1), stride, pad, 1):
        w = _matrix(m, dtype)
        return lambda x: conv1x1(x, w, bias)
    if groups == o == m.in_channels and o % 4 == 0 and kh * kw > 1:
        taps = swin.derived((kh, kw, o), dtype, lambda: m.weight.detach().double().numpy()[:, 0].transpose(1, 2, 0))
        b = bias if bias is not None else mx.zeros((o,), dtype)
        return lambda x: ops.depthwise(x, taps, b, stride, pad, dil)
    w = swin.derived((o, kh, kw, ig), dtype, lambda: m.weight.detach().double().numpy().transpose(0, 2, 3, 1))
    return lambda x: (
        mx.conv2d(x, w, stride=stride, padding=pad, dilation=dil, groups=groups)
        if bias is None
        else mx.conv2d(x, w, stride=stride, padding=pad, dilation=dil, groups=groups) + bias
    )


def _fused(m: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """`net._Fused`: the folded convolution and its ReLU."""
    conv = _conv(m.conv, dtype)
    return lambda x: _relu(conv(x))


def _max5(x: mx.array) -> mx.array:
    """`MaxPool2d(5, 1, 2)` of a non-negative map (zero padding is exact after a ReLU)."""
    h, w = x.shape[1:3]
    p = mx.pad(x, [(0, 0), (2, 2), (0, 0), (0, 0)])
    x = functools.reduce(mx.maximum, [p[:, i : i + h] for i in range(5)])
    p = mx.pad(x, [(0, 0), (0, 0), (2, 2), (0, 0)])
    return functools.reduce(mx.maximum, [p[:, :, i : i + w] for i in range(5)])


def _sppf(m: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    cv1, cv2 = _fused(m.cv1, dtype), _fused(m.cv2, dtype)

    def apply(x: mx.array) -> mx.array:
        x = cv1(x)
        y1 = _max5(x)
        y2 = _max5(y1)
        return cv2(mx.concatenate([x, y1, y2, _max5(y2)], axis=-1))

    return apply


def _multi_scale(m: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """`x + bn(dw3(x) + dw3_dilated(x))`, the batch norm folded into both kernels."""
    c = m.branch1.out_channels
    zero = mx.zeros((c,), dtype)
    shift = swin.derived((c,), dtype, lambda: _bn(m.bn)[1])

    def taps(conv: Any) -> mx.array:
        return swin.derived(
            (3, 3, c), dtype, lambda: conv.weight.detach().double().numpy()[:, 0].transpose(1, 2, 0) * _bn(m.bn)[0]
        )

    t1, t2 = taps(m.branch1), taps(m.branch2)
    return lambda x: (
        x + ops.depthwise(x, t1, shift, (1, 1), (1, 1), (1, 1)) + ops.depthwise(x, t2, zero, (1, 1), (2, 2), (2, 2))
    )


def _strip_pooling(m: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """`x * sigmoid(scale * (row mean + column mean) + shift)` (the gate's depthwise 1x1 conv)."""
    conv = m.gate_conv[0]
    c = conv.out_channels
    scale = swin.derived((c,), dtype, lambda: conv.weight.detach().double().numpy().reshape(c))
    shift = swin.arr(conv.bias, dtype)

    def apply(x: mx.array) -> mx.array:
        g = x.mean(axis=2, keepdims=True) + x.mean(axis=1, keepdims=True)
        return x * mx.sigmoid(g * scale + shift)

    return apply


def _channel_attention(m: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    first, second = m.fc[0], m.fc[2]
    w1, w2 = _matrix(first, dtype), _matrix(second, dtype)

    def apply(x: mx.array) -> mx.array:
        g = mx.sigmoid(_relu(x.mean(axis=(1, 2)) @ w1) @ w2)
        return x * g[:, None, None, :]

    return apply


def _global_context(m: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """`x + transform(softmax-weighted sum of x over the positions)`."""
    c = m.context_weight.in_channels
    wc = _matrix(m.context_weight, dtype)
    bc = swin.arr(m.context_weight.bias, dtype)
    up, down = m.transform[0], m.transform[3]
    w1, b1 = _matrix(up, dtype), swin.arr(up.bias, dtype)
    w2, b2 = _matrix(down, dtype), swin.arr(down.bias, dtype)

    def apply(x: mx.array) -> mx.array:
        n, h, w, _ = x.shape
        flat = x.reshape(n, h * w, c)
        logits = mx.softmax((flat @ wc + bc).astype(mx.float32), axis=1).astype(x.dtype)  # [n, hw, 1]
        context = (logits.transpose(0, 2, 1) @ flat)[:, 0]  # [n, c]
        t = mx.addmm(b2, _relu(mx.addmm(b1, context, w1)), w2)
        return x + t[:, None, None, :]

    return apply


def _cross_scale(m: Any, dtype: mx.Dtype) -> Callable[[mx.array, mx.array], tuple[mx.array, mx.array]]:
    """`MinimalCrossScale`: nearest-up of the projected coarse map, average-pooled projection of the fine one."""
    to_high = _matrix(m.low_to_high, dtype, _CROSS)
    to_low = _matrix(m.high_to_low, dtype, _CROSS)

    def exchange(high: mx.array, low: mx.array) -> tuple[mx.array, mx.array]:
        n, h, w, c = high.shape
        pooled = high.reshape(n, h // 2, 2, w // 2, 2, c).mean(axis=(2, 4)).astype(high.dtype)
        up = (low @ to_high)[:, :, None, :, None, :]
        return (high.reshape(n, h // 2, 2, w // 2, 2, c) + up).reshape(n, h, w, c), low + pooled @ to_low

    return exchange


class _Fusion:
    """`UltraLightFusion`: `relu(bn(proj_high(x_high) + proj_low(upsample(x_low))))`, `proj_low` runs first."""

    def __init__(self, m: Any, dtype: mx.Dtype) -> None:
        """Fold the batch norm into both projections."""
        out = m.proj_high.out_channels
        self.high = swin.derived(
            (m.proj_high.in_channels, out), dtype, lambda: _dense(m.proj_high) * _bn(m.bn)[0][None, :]
        )
        self.low = swin.derived(
            (m.proj_low.in_channels, out), dtype, lambda: _dense(m.proj_low) * _bn(m.bn)[0][None, :]
        )
        self.bias = swin.derived((out,), dtype, lambda: _bn(m.bn)[1])

    def __call__(self, high: mx.array, low: mx.array) -> mx.array:
        """Fuse the fine map `high` with the coarse `low` (any size ratio of two)."""
        h, w = high.shape[1:3]
        lh, lw = low.shape[1:3]
        up = ops.bilinear_nhwc(conv1x1(low, self.low, None), (h, w), (lh / h, lw / w), align=False)
        return _relu(conv1x1(high, self.high, self.bias) + up)


def _convex_up(m: Any, dtype: mx.Dtype) -> Callable[[mx.array, mx.array], mx.array]:
    """`FastConvexUpsample` (x2): `[B, h, w, C]` features and `[B, h, w]` depth -> `[B, 2h, 2w]`, ReLU."""
    if m.unfold:
        first, last = m.mask_pred[0], m.mask_pred[3]
        a, b = _conv(first, dtype), _conv(last, dtype)

        def up(feat: mx.array, depth: mx.array) -> mx.array:
            n, h, w, _ = feat.shape
            mask = mx.softmax(b(_relu(a(feat))).astype(mx.float32).reshape(n, h, w, 9, 4), axis=3)
            p = mx.pad(depth.astype(mx.float32), [(0, 0), (1, 1), (1, 1)], mode="edge")
            near = mx.stack([p[:, dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3)], axis=-1)
            y = (mask * near[..., None]).sum(axis=3).reshape(n, h, w, 2, 2)
            return _relu(y.transpose(0, 1, 3, 2, 4).reshape(n, 2 * h, 2 * w))

        return up
    wc = m.where_conv
    reduce_, depthwise, out = _conv(wc[0], dtype), _conv(wc[3], dtype), _conv(wc[6], dtype)

    def blend(feat: mx.array, depth: mx.array) -> mx.array:
        n, h, w, _ = feat.shape
        alpha = out(_relu(depthwise(_relu(reduce_(feat)))))  # [n, h, w, 1]
        alpha = mx.sigmoid(mlx_conv.resize(alpha.astype(mx.float32), (2 * h, 2 * w)))[..., 0]
        d = depth.astype(mx.float32)[..., None]
        bilinear = mlx_conv.resize(d, (2 * h, 2 * w))[..., 0]
        nearest = mx.broadcast_to(d[:, :, None, :, None, 0], (n, h, 2, w, 2)).reshape(n, 2 * h, 2 * w)
        return _relu(alpha * nearest + (1.0 - alpha) * bilinear)

    return blend


class Network:
    """The fused ZipDepth network of one loaded model: normalised `[B, H, W, 3]` -> inverse depth `[B, H, W]`."""

    def __init__(self, net: Any, dtype: str) -> None:
        """The arrays of the fused torch `ZipDepth` (or its meta skeleton on a cache hit)."""
        dt = getattr(mx, dtype)
        enc, dec = net.encoder, net.decoder
        self.stem = [_fused(enc.stem_half, dt), _fused(enc.stem_quarter, dt)]
        self.stage1 = [_fused(b, dt) for b in enc.stage1]
        self.down2 = _fused(enc.down2, dt)
        self.stage2 = [_fused(b, dt) for b in list(enc.stage2)[:-2]]
        self.mix2 = [_multi_scale(enc.stage2[-2], dt), _strip_pooling(enc.stage2[-1], dt)]
        self.down3 = _fused(enc.down3, dt)
        self.stage3 = [_fused(b, dt) for b in list(enc.stage3)[:-2]]
        self.mix3 = [_channel_attention(enc.stage3[-2], dt), _global_context(enc.stage3[-1], dt)]
        self.down4 = _fused(enc.down4, dt)
        self.stage4 = [_fused(b, dt) for b in enc.stage4]
        self.spp = _sppf(enc.spp, dt)
        self.cross = _cross_scale(enc.cross_scale, dt)
        self.proj4 = _fused(dec.proj4, dt)
        self.fuse = [_Fusion(m, dt) for m in (dec.fuse3, dec.fuse2, dec.fuse1, dec.fuse_half)]
        self.head = _conv(dec.head_half, dt)
        self.up = _convex_up(dec.convex_up, dt)
        self.dtype = dt
        self._run = mx.compile(self._forward)

    @staticmethod
    def _chain(ops_: list[Callable[[mx.array], mx.array]], x: mx.array) -> mx.array:
        for op in ops_:
            x = op(x)
        return x

    def _forward(self, x: mx.array) -> mx.array:
        s_half = self.stem[0](x)
        s1 = self._chain(self.stage1, self.stem[1](s_half))
        s2 = self._chain(self.mix2, self._chain(self.stage2, self.down2(s1)))
        s3 = self._chain(self.mix3, self._chain(self.stage3, self.down3(s2)))
        s4 = self.spp(self._chain(self.stage4, self.down4(s3)))
        s3, s4 = self.cross(s3, s4)
        f = self.fuse[0](s3, self.proj4(s4))
        f = self.fuse[1](s2, f)
        f = self.fuse[2](s1, f)
        f = self.fuse[3](s_half, f)
        return self.up(f, self.head(f)[..., 0])

    def __call__(self, x: mx.array) -> mx.array:
        """Inverse depth `[B, H, W]` (float32, lazy) of a normalised NHWC batch in the run dtype."""
        return self._run(x.astype(self.dtype))
