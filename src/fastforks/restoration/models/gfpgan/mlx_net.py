"""GFPGAN v1.4 (clean) on Apple MLX, hand-written (`fastforks.shared.mlx_conv`'s convs): NHWC, the run dtype.

The network of `model.Portable` (`GFPGANv1Clean.forward(x, return_rgb=False, randomize_noise=False)[0]`): a U-Net
encoder (`ResBlock`s with 2 x 2 average downsampling: bilinear 0.5 without align corners is exactly that), a linear
layer to the 18 style codes, the StyleGAN2 decoder with the U-Net decoder's SFT (`scale * x + shift` on the second half
of the channels of every first style conv) between its style convs.

Modulated convolutions are not folded into per-call weights: `conv(x * s, W) * d` with the weights `W` static (their
Winograd transforms stay per-weight) and the demodulation `d = gain * rsqrt(s^2 @ sum_k W^2 + eps)` one small
float32 product (`sum_k W^2` is a cached `[in, out]` array). The bilinear upsampling of an upsampling style conv
runs after the modulation (a per-channel scale commutes with it), on the smaller map. Noise: the checkpoint's noise
buffers times each style conv's noise weight (`randomize_noise=False`), folded in the conversion; the bias is added
with it in the epilogue `leaky_relu(conv * d + noise + bias)`.
"""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

import functools
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from fastforks._core.mlx import mx
from fastforks.shared import mlx_conv
from fastforks.shared.swin_sr import mlx_net as swin

if TYPE_CHECKING:
    from .net import GFPGANv1Clean

LAYOUT = "gfpgan-v1"
SOURCES = (Path(__file__), Path(mlx_conv.__file__), Path(swin.__file__))

_SQRT2 = 2**0.5


def lrelu(x: mx.array) -> mx.array:
    """`LeakyReLU(0.2)`."""
    return mx.maximum(x, x * 0.2)


def down2(x: mx.array) -> mx.array:
    """`F.interpolate(x, scale_factor=0.5, mode="bilinear")` of an NHWC map: the mean of each 2 x 2 block."""
    return (x[:, ::2, ::2] + x[:, ::2, 1::2] + x[:, 1::2, ::2] + x[:, 1::2, 1::2]) * 0.25


def up2(x: mx.array) -> mx.array:
    """`F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)` of an NHWC map (one kernel)."""
    from fastforks.kernels.graph_mlx import ops  # noqa: PLC0415 - Metal only

    return ops.bilinear_nhwc(x, (2 * x.shape[1], 2 * x.shape[2]), (0.5, 0.5), align=False)


class ResBlock:
    """`ResBlock`: `conv1`, LeakyReLU, resample, `conv2`, LeakyReLU, plus the 1 x 1 skip of the resampled input."""

    def __init__(self, block: Any, dtype: mx.Dtype) -> None:
        """The arrays of `block` (float32, or the meta skeleton on a cache hit)."""
        self.conv1, self.conv2 = mlx_conv.Conv(block.conv1, dtype), mlx_conv.Conv(block.conv2, dtype)
        self.skip = mlx_conv.Conv(block.skip, dtype)
        self.up = block.scale_factor > 1

    def __call__(self, x: mx.array) -> mx.array:
        """The block on an NHWC map."""
        out = lrelu(self.conv1(x))
        if self.up:  # both linear, the skip's 1 x 1 conv has no bias: it runs before the upsampling
            return lrelu(self.conv2(up2(out))) + up2(self.skip(x))
        return lrelu(self.conv2(down2(out))) + self.skip(down2(x))


class ModConv:
    """A `ModulatedConv2d`: `conv(x * style, W)`, its demodulation factor (gain folded) separate."""

    def __init__(self, m: Any, dtype: mx.Dtype, gain: float) -> None:
        """The arrays of `m` (float32, or the meta skeleton on a cache hit)."""
        k = int(m.kernel_size)
        w = m.weight[0]  # [out, in, k, k]
        layer = SimpleNamespace(weight=w, bias=None, stride=(1, 1), padding=(k // 2, k // 2), dilation=(1, 1), groups=1)
        self.conv = mlx_conv.Conv(layer, dtype)
        self.mod_w, self.mod_b = swin.linear(m.modulation, dtype)
        co, ci = int(w.shape[0]), int(w.shape[1])
        self.w2 = (
            swin.derived((ci, co), dtype, lambda: (w.detach().double().numpy() ** 2).sum(axis=(2, 3)).T)
            if m.demodulate
            else None
        )
        self.eps, self.gain, self.up = float(m.eps), gain, m.sample_mode == "upsample"

    def __call__(self, x: mx.array, latent: mx.array) -> tuple[mx.array, mx.array]:
        """`(conv(x * s), d)`: `d`: the `[B, out]` float32 output factor."""
        s = swin.dense(latent, self.mod_w, self.mod_b)
        top = mx.maximum(mx.max(mx.abs(s.astype(mx.float32)), axis=-1, keepdims=True), 1e-6)  # [B, 1]
        x = x * (s / top.astype(s.dtype))[:, None, None, :]  # style scaled to at most 1: no fp16 overflow in the conv
        if self.up:
            x = up2(x)
        y = self.conv(x)
        if self.w2 is None:
            return y, top * self.gain
        s2 = mx.square(s.astype(mx.float32))
        return y, mx.rsqrt(mx.matmul(s2, self.w2.astype(mx.float32)) + self.eps) * (self.gain * top)


class StyleConv:
    """A `StyleConv`: the modulated conv times sqrt(2), plus the noise and the bias, LeakyReLU."""

    def __init__(self, sc: Any, noise: Any, dtype: mx.Dtype) -> None:
        """`noise`: the decoder's noise buffer of this layer."""
        self.mod = ModConv(sc.modulated_conv, dtype, _SQRT2)
        shape = (1, *(int(n) for n in noise.shape[2:]), 1)
        self.noise = swin.derived(
            shape,
            dtype,
            lambda: sc.weight.detach().double().numpy() * noise.detach().double().numpy()[0, 0][None, :, :, None],
        )
        self.bias = swin.arr(sc.bias.reshape(-1), dtype)

    def __call__(self, x: mx.array, latent: mx.array) -> mx.array:
        """The layer on an NHWC map."""
        y, d = self.mod(x, latent)
        return lrelu(y * d[:, None, None, :].astype(y.dtype) + (self.noise + self.bias))


class ToRGB:
    """A `ToRGB`: the 1 x 1 modulated conv (no demodulation), the bias, plus the upsampled skip."""

    def __init__(self, tr: Any, dtype: mx.Dtype) -> None:
        """The arrays of `tr`."""
        self.mod = ModConv(tr.modulated_conv, dtype, 1.0)
        self.bias = swin.arr(tr.bias.reshape(-1), dtype)

    def __call__(self, x: mx.array, latent: mx.array, skip: mx.array | None) -> mx.array:
        """The RGB map of the features `x`."""
        y, d = self.mod(x, latent)
        y = y * d[:, None, None, :].astype(y.dtype) + self.bias
        return y if skip is None else y + up2(skip)


class Network:
    """`GFPGANv1Clean.forward`: `[B, 3, H, W]` float32 in `[0, 1]` (H = W = 512) -> `[B, 3, H, W]` in `[0, 1]`."""

    def __init__(self, net: GFPGANv1Clean, dtype: str) -> None:
        """The arrays of `net` (float32, or the meta skeleton on a cache hit) in `dtype`."""
        dt = getattr(mx, dtype)
        self.dtype = dt
        self.first = mlx_conv.Conv(net.conv_body_first, dt)
        self.down = [ResBlock(b, dt) for b in net.conv_body_down]
        self.final = mlx_conv.Conv(net.final_conv, dt)
        lin = net.final_linear  # the flattened map is NHWC here: the weight's input axis (c, h, w) -> (h, w, c)
        c = int(net.final_conv.out_channels)
        out = int(lin.weight.shape[0])
        self.lin_w = swin.derived(
            (int(lin.weight.shape[1]), out),
            dt,
            lambda: lin.weight.detach().double().numpy().reshape(out, c, 4, 4).transpose(2, 3, 1, 0).reshape(-1, out),
        )
        self.lin_b = swin.arr(lin.bias, dt)
        self.up = [ResBlock(b, dt) for b in net.conv_body_up]
        cond_scale: Any = net.condition_scale
        cond_shift: Any = net.condition_shift
        self.scale = [(mlx_conv.Conv(s[0], dt), mlx_conv.Conv(s[2], dt)) for s in cond_scale]
        self.shift = [(mlx_conv.Conv(s[0], dt), mlx_conv.Conv(s[2], dt)) for s in cond_shift]
        d = net.stylegan_decoder
        noise = [getattr(d.noises, f"noise{i}") for i in range(1 + len(d.style_convs))]
        layers = [d.style_conv1, *d.style_convs]
        self.const = swin.arr(d.constant_input.weight.permute(0, 2, 3, 1), dt)
        self.convs = [StyleConv(sc, n, dt) for sc, n in zip(layers, noise, strict=True)]
        self.rgb1 = ToRGB(d.to_rgb1, dt)
        self.rgbs = [ToRGB(r, dt) for r in d.to_rgbs]
        self.styles = int(out // d.num_style_feat)
        self._steps = [
            mx.compile(self._encode),
            mx.compile(self._start),
            *(mx.compile(functools.partial(f, j)) for j in range(len(self.up)) for f in (self._first, self._second)),
        ]

    def _sft(self, convs: tuple[mlx_conv.Conv, mlx_conv.Conv], feat: mx.array) -> mx.array:
        first, second = convs
        return second(lrelu(first(feat)))

    def _encode(self, image: mx.array) -> tuple[mx.array, ...]:
        """The encoder on `[B, H, W, 3]` in `[0, 1]`: the U-Net features, the style codes and the skips."""
        with mlx_conv.mode():
            feat = lrelu(self.first(image * 2 - 1))
            skips = []
            for block in self.down:
                feat = block(feat)
                skips.append(feat)
            feat = lrelu(self.final(feat))
            b = feat.shape[0]
            latent = swin.dense(feat.reshape(b, -1), self.lin_w, self.lin_b).reshape(b, self.styles, -1)
            return feat, latent, *skips

    def _start(self, latent: mx.array) -> tuple[mx.array, mx.array]:
        """The constant input through the first style conv and `to_rgb1`."""
        with mlx_conv.mode():
            out = self.convs[0](mx.broadcast_to(self.const, (latent.shape[0], *self.const.shape[1:])), latent[:, 0])
            return out, self.rgb1(out, latent[:, 1], None)

    def _first(
        self, j: int, out: mx.array, feat: mx.array, enc: mx.array, latent: mx.array
    ) -> tuple[mx.array, mx.array]:
        """The decoder level `j`, first half: the upsampling style conv and the U-Net block."""
        with mlx_conv.mode():
            return self.convs[2 * j + 1](out, latent[:, 2 * j + 1]), self.up[j](feat + enc)

    def _second(
        self, j: int, out: mx.array, skip: mx.array, feat: mx.array, latent: mx.array
    ) -> tuple[mx.array, mx.array]:
        """The decoder level `j`, second half: the SFT, the second style conv and `to_rgb`."""
        with mlx_conv.mode():
            i = 2 * j + 1
            half = out.shape[-1] // 2
            out = mx.concatenate(
                [out[..., :half], out[..., half:] * self._sft(self.scale[j], feat) + self._sft(self.shift[j], feat)],
                axis=-1,
            )
            out = self.convs[i + 1](out, latent[:, i + 1])
            return out, self.rgbs[j](out, latent[:, i + 2], skip)

    def __call__(self, x: mx.array) -> mx.array:
        """`[B, 3, H, W]` float32 in `[0, 1]` -> `[B, 3, H, W]` float32 in `[0, 1]`, stepwise."""
        feat, latent, *skips = self._steps[0](x.transpose(0, 2, 3, 1).astype(self.dtype))
        mx.eval(feat, latent, *skips)
        out, skip = self._steps[1](latent)
        mx.eval(out, skip)
        for j in range(len(self.up)):
            out, feat = self._steps[2 + 2 * j](out, feat, skips.pop(), latent)
            mx.eval(out, feat)
            out, skip = self._steps[3 + 2 * j](out, skip, feat, latent)
            mx.eval(out, skip)
        y = ((skip.astype(mx.float32) + 1) * 0.5).transpose(0, 3, 1, 2)
        mx.eval(y)
        return y


def network(net: GFPGANv1Clean, dtype: str) -> Network:
    """The MLX network of a GFPGANv1Clean (float32, or the meta skeleton) in `dtype`."""
    return Network(net, dtype)


__all__ = ["LAYOUT", "SOURCES", "Network", "network"]
