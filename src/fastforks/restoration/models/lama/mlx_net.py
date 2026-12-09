"""Big-LaMa (a fast-Fourier-convolution ResNet inpainter) on Apple MLX, hand-written: NHWC (`mlx_conv`).

The network of `net.ffc.FFCResNetGenerator`: a 7 x 7 stem, three stride-2 reflect-padded 3 x 3 convolutions (the last
one splits its 512 channels 128 local / 384 global), 18 residual blocks of two FFC layers, three transposed
convolutions and a 7 x 7 output convolution with a sigmoid. The local and global channels live in one tensor
(`[local | global]`, as upstream's concatenation); a local output sums the local and global 3 x 3 convolutions, which is
one convolution on the concatenation. The Fourier unit (real FFT over the spatial axes, a 1 x 1 convolution on the
interleaved real / imaginary channels, inverse FFT) runs in float32 on weights rounded to the run dtype, as upstream's
fp16 network does. Every BatchNorm is folded into the convolution before it in the conversion.

The transforms are matrix products (`_forward` / `_inverse`) rather than `mx.fft`: MLX compiles its FFT pipelines for
every new length (M1 Pro, shader cache missed: 0.2 to 0.6 s), while the matrix kernels are shared by all sizes and the
matrices take a few ms to build. `mx.fft` runs only on large images (`_by_matrices`): the matrix products' work grows
faster with the sides and there costs warm time (M1 Pro, float16, features h x w: 256 x 384 +2 %, 384 x 75 +4 %,
500 x 75 +7 %). Below those bounds they are as fast or faster, power-of-two sides included, and more accurate.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from fastforks._core.mlx import mx, runtime_scalar
from fastforks.shared import mlx_conv
from fastforks.shared.mlx_skeleton import class_name

if TYPE_CHECKING:
    from .net.ffc import FFCResNetGenerator

LAYOUT = "lama-v1"
SOURCES = (Path(__file__), Path(mlx_conv.__file__), Path(__file__).with_name("net") / "ffc.py")
LOCAL = 128  # channels of the local part of the 512 bottleneck channels
# the Fourier unit's features (image sides / 8) transformed by matrix products: height, width and their product
DFT_MAX_H, DFT_MAX_W, DFT_MAX_AREA = 288, 480, 74_000


def _by_matrices(h: int, w: int) -> bool:
    return h <= DFT_MAX_H and w <= DFT_MAX_W and h * w <= DFT_MAX_AREA


@functools.lru_cache(maxsize=8)
def _matrices(h: int, w: int) -> tuple[mx.array, ...]:
    """The orthonormal real 2D DFT of an `h x w` plane as float32 matrices: forward along w, along h, inverse along w.

    Complex products are real ones on `[real; imaginary]` stacks. The inverse along h is the transpose of the forward
    one. The angles are reduced in integers first, so no entry carries the rounding of a large angle. Empty for the
    sizes `mx.fft` transforms.
    """
    if not _by_matrices(h, w):
        return ()
    half = w // 2 + 1

    def angles(rows: int, n: int) -> np.ndarray:
        return (np.outer(np.arange(rows), np.arange(n)) % n) * (2 * math.pi / n)

    scale = 1 / math.sqrt(h * w)
    a, b = angles(half, w), angles(h, h)
    cos, sin = np.cos(b), np.sin(b)
    twice = np.full(half, 2.0)  # the bins left out are the conjugates of these
    twice[0] = 1
    if w % 2 == 0:
        twice[-1] = 1

    def array(m: np.ndarray) -> mx.array:
        return mx.array(m.astype(np.float32))

    return (
        array(np.concatenate([np.cos(a), -np.sin(a)]) * scale),  # [2 half, w]
        array(np.block([[cos, sin], [-sin, cos]])),  # [2h, 2h]
        array(np.concatenate([np.cos(a).T * twice, -np.sin(a).T * twice], axis=1) * scale),  # [w, 2 half]
    )


def _forward(x: mx.array, matrices: tuple[mx.array, ...]) -> mx.array:
    """The orthonormal real FFT over the spatial axes of float32 `[B, h, w, c]` as `[B, h, w / 2 + 1, c, 2]`.

    `matrices`: `_matrices(h, w)`, passed in so that a compiled caller takes them as inputs instead of keeping the
    matrices of every size it has traced.
    """
    b, h, w, c = x.shape
    half = w // 2 + 1
    if not matrices:
        spec = mx.fft.rfft2(x, axes=[1, 2]) * runtime_scalar(1 / math.sqrt(h * w), mx.float32)
        return mx.stack([mx.real(spec), mx.imag(spec)], axis=-1)
    along_w, along_h, _ = matrices
    y = mx.matmul(along_w, x.reshape(b * h, w, c)).reshape(b, h, 2, half * c)
    y = mx.matmul(along_h, y.transpose(0, 2, 1, 3).reshape(b, 2 * h, half * c))
    return y.reshape(b, 2, h, half, c).transpose(0, 2, 3, 4, 1)


def _inverse(z: mx.array, w: int, matrices: tuple[mx.array, ...]) -> mx.array:
    """The inverse of `_forward` for a plane of width `w`: float32 `[B, h, w, c]`."""
    b, h, half, c, _ = z.shape
    if not matrices:
        spec = z[..., 0] + 1j * z[..., 1]
        return mx.fft.irfft2(spec, s=(h, w), axes=[1, 2]) * runtime_scalar(math.sqrt(h * w), mx.float32)
    _, along_h, along_w = matrices
    y = mx.matmul(along_h.T, z.transpose(0, 4, 1, 2, 3).reshape(b, 2 * h, half * c))
    y = y.reshape(b, 2, h, half * c).transpose(0, 2, 1, 3).reshape(b * h, 2 * half, c)
    return mx.matmul(along_w, y).reshape(b, h, w, c)


def _is(m: Any, name: str) -> bool:  # noqa: ANN401 - torch module
    return class_name(m) == name


class _Spectral:
    """`SpectralTransform` (1 x 1, Fourier unit, 1 x 1) of the global channels."""

    def __init__(self, st: Any, bn: Any, dt: mx.Dtype) -> None:  # noqa: ANN401 - torch modules
        self.conv1 = mlx_conv.Conv(st.conv1[0], dt, bn=st.conv1[1])
        self.fu = mlx_conv.Conv(st.fu.conv_layer, dt, bn=st.fu.bn)
        self.conv2 = mlx_conv.Conv(st.conv2, dt, bn=bn, shift=False, bias=False)  # the bias is the other term's

    def __call__(self, x: mx.array, matrices: tuple[mx.array, ...]) -> mx.array:
        s = mx.maximum(self.conv1(x), 0)
        b, h, w, c = s.shape
        z = _forward(s.astype(mx.float32), matrices).reshape(b, h, w // 2 + 1, 2 * c)  # channel c * 2 + re / im
        wt = self.fu.w.reshape(2 * c, 2 * c).T.astype(mx.float32)
        z = mx.maximum(mx.matmul(z, wt) + cast("mx.array", self.fu.b).astype(mx.float32), 0).reshape(
            b, h, w // 2 + 1, c, 2
        )
        out = _inverse(z, w, matrices)
        return self.conv2(s + out.astype(s.dtype))


class _Ffc:
    """`FFC_BN_ACT` of a residual block (3 x 3, reflect padding 1, global ratio 0.75 both ways) with its ReLUs."""

    def __init__(self, m: Any, dt: mx.Dtype) -> None:  # noqa: ANN401 - torch module
        f = m.ffc
        self.local = mlx_conv.Conv(f.convl2l, dt, bn=m.bn_l, more=(f.convg2l,))  # [local | global] -> local
        self.to_global = mlx_conv.Conv(f.convl2g, dt, bn=m.bn_g)
        self.spectral = _Spectral(f.convg2g, m.bn_g, dt)

    def __call__(self, x: mx.array, matrices: tuple[mx.array, ...]) -> mx.array:
        xp = mlx_conv.reflect_pad(x, 1)
        out_g = self.to_global(xp[..., :LOCAL]) + self.spectral(x[..., LOCAL:], matrices)
        return mx.maximum(mx.concatenate([self.local(xp), out_g], axis=-1), 0)


class Network:
    """`FFCResNetGenerator.forward`: `[B, H, W, 4]` (masked image, mask; H, W multiples of 8) -> `[B, H, W, 3]`."""

    def __init__(self, net: FFCResNetGenerator, dtype: str) -> None:
        """The arrays of `net` (float32, or the meta skeleton on a cache hit) in `dtype`, the norms folded in."""
        dt = getattr(mx, dtype)
        layers: list[Any] = list(net.model)
        stem, *downs = (m for m in layers if _is(m, "FFC_BN_ACT"))
        self.stem = mlx_conv.Conv(stem.ffc.convl2l, dt, bn=stem.bn_l)
        self.downs = [mlx_conv.Conv(m.ffc.convl2l, dt, bn=m.bn_l) for m in downs]
        last = downs[-1]
        self.split = mlx_conv.Conv(last.ffc.convl2g, dt, bn=last.bn_g)
        self.blocks = [(_Ffc(b.conv1, dt), _Ffc(b.conv2, dt)) for b in layers if _is(b, "FFCResnetBlock")]
        ups = [m for m in layers if _is(m, "ConvTranspose2d")]
        norms = [m for m in layers if _is(m, "BatchNorm2d")]
        self.ups = [mlx_conv.ConvT(u, dt, bn=bn) for u, bn in zip(ups, norms, strict=True)]
        self.out = mlx_conv.Conv(layers[-2], dt)
        self._head = mx.compile(self._encode)
        self._blocks = [mx.compile(lambda x, m, f=first, g=second: x + g(f(x, m), m)) for first, second in self.blocks]
        self._up = mx.compile(self._upsample)
        self._tail = mx.compile(self._output)

    def _encode(self, x: mx.array) -> mx.array:
        x = mx.maximum(self.stem(mlx_conv.reflect_pad(x, 3)), 0)
        for conv in self.downs[:-1]:
            x = mx.maximum(conv(mlx_conv.reflect_pad(x, 1)), 0)
        xp = mlx_conv.reflect_pad(x, 1)
        return mx.maximum(mx.concatenate([self.downs[-1](xp), self.split(xp)], axis=-1), 0)

    def _upsample(self, x: mx.array) -> mx.array:
        for up in self.ups:
            x = mx.maximum(up(x), 0)
        return x

    def _output(self, x: mx.array) -> mx.array:
        return mx.sigmoid(self.out(mlx_conv.reflect_pad(x, 3)))

    def __call__(self, x: mx.array) -> mx.array:
        """The inpainted RGB (sigmoid) of the NHWC input `x`.

        Evaluated block by block: one lazy graph of all 18 blocks keeps every Fourier intermediate alive (5x the peak).
        The output convolution is evaluated apart from the upsampling, whose intermediates are then freed first (the
        decoder holds the peak: 16 % less at 2048 x 2048).
        """
        with mlx_conv.mode():
            x = self._head(x)
            mx.eval(x)
            matrices = _matrices(x.shape[1], x.shape[2])
            for block in self._blocks:
                x = block(x, matrices)
                mx.eval(x)
            x = self._up(x)
            mx.eval(x)
            return self._tail(x)


def network(net: FFCResNetGenerator, dtype: str) -> Network:
    """The MLX network of a generator (float32, or the meta skeleton) in `dtype`."""
    return Network(net, dtype)
