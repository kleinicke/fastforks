"""Building blocks of the hand-written MLX stereo networks: weights through the conversion cache, folded convolutions.

For the stereo families' `mlx_net.py` (fast_acvnet, gwcnet, ...). A builder walks the vendored PyTorch network and
makes every weight-derived array through `Weights`, which declares the array's final shape up front and reads it via
`mlx_port.tensor`: the first load folds the batch norms and transposes in numpy (`Weights.conv` ...) and records the
arrays, every later load takes them from the conversion cache without a checkpoint (the module `mlx_port`).

Layouts (channels last): a 2-D convolution weight `[O, kh, kw, I]`, a 3-D one `[O, kd, kh, kw, I]`, a transposed 2-D
one `[O, kh, kw, I]`, a transposed 3-D one stays `[I, O, kd, kh, kw]` (the layout `mlx_strips._conv_transpose3d_phases`
takes), a depthwise one `[kh, kw, C]`.
"""

from __future__ import annotations

import functools
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import ThreadDict, mx
from fastforks.kernels.graph_mlx.ops import depthwise
from fastforks.shared import mlx_port, mlx_strips
from fastforks.shared.mlx_strips import _conv_transpose3d_phases

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "Weights",
    "arr",
    "concat_volume",
    "conv2d",
    "conv3d",
    "deconv3d",
    "folded",
    "leaky",
    "mobile",
    "relu",
    "relu6",
    "resnet",
]

Conv = tuple[mx.array, mx.array, int, int]  # weight [O, k.., I], bias, stride, padding
Dilated = tuple[mx.array, mx.array, int, int, int]  # the same plus the dilation


def arr(shape: tuple[int, ...], dtype: mx.Dtype, make: Callable[[], np.ndarray]) -> mx.array:
    """The array of `shape` that `make()` computes from weight values, in `dtype` (cached: `make` not run on a hit)."""

    def convert() -> mx.array:
        a = make()
        if a.shape != shape:
            msg = f"MLX stereo port: built {a.shape}, declared {shape}"
            raise AssertionError(msg)
        return mx.array(np.ascontiguousarray(a, np.float32)).astype(dtype)

    return mlx_port.tensor(SimpleNamespace(shape=shape), dtype, convert)


def folded(conv: Any, norm: Any = None, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN401 - torch modules
    """A convolution's weight and bias with its batch norm (or None) folded in; `axis`: the weight's output axis."""
    w = conv.weight.detach().float().numpy()
    b = np.zeros(w.shape[axis], np.float32) if conv.bias is None else conv.bias.detach().float().numpy()
    if norm is not None:
        scale = norm.weight.detach().float().numpy().astype(np.float64) / np.sqrt(
            norm.running_var.float().numpy().astype(np.float64) + norm.eps
        )
        shape = [1] * w.ndim
        shape[axis] = -1
        w = (w * scale.reshape(shape)).astype(np.float32)
        b = (norm.bias.detach().float().numpy() + (b - norm.running_mean.float().numpy()) * scale).astype(np.float32)
    return w, b


def leaky(x: mx.array) -> mx.array:
    """LeakyReLU(0.01)."""
    return mx.maximum(x, 0.01 * x)


def relu(x: mx.array) -> mx.array:
    """ReLU."""
    return mx.maximum(x, 0)


def relu6(x: mx.array) -> mx.array:
    """ReLU6."""
    return mx.clip(x, 0, 6)


def _norm(m: Any) -> Any:  # noqa: ANN401 - a vendored `BasicConv`
    return m.bn if m.use_bn else None


def _cb(seq: Any) -> Any:  # noqa: ANN401 - torch modules
    """The `(conv, batch norm)` pair of a `convbn(...)` Sequential, or of the Sequential `(convbn, ReLU)` around it."""
    return seq if hasattr(seq[0], "weight") else seq[0]


class Weights:
    """Cache-ready copies of the vendored modules' weights in one MLX dtype."""

    def __init__(self, dtype: mx.Dtype) -> None:
        """Weights read in `dtype`."""
        self.dtype = dtype

    def a(self, shape: tuple[int, ...], make: Callable[[], np.ndarray]) -> mx.array:
        """`arr` in this dtype."""
        return arr(shape, self.dtype, make)

    def _pair(
        self,
        conv: Any,  # noqa: ANN401 - torch modules
        norm: Any,  # noqa: ANN401
        perm: tuple[int, ...],
        axis: int = 0,
    ) -> tuple[mx.array, mx.array]:
        fold = functools.cache(lambda: folded(conv, norm, axis))
        shape = tuple(int(n) for n in conv.weight.shape)
        out = shape[axis]
        return (
            self.a(tuple(shape[i] for i in perm), lambda: fold()[0].transpose(perm)),
            self.a((out,), lambda: fold()[1]),
        )

    def conv(self, conv: Any, norm: Any = None) -> Conv:  # noqa: ANN401 - torch modules of the vendored net
        """A 2-D / 3-D convolution (batch norm folded in): weight `[O, k.., I]`, bias, stride, padding."""
        nd = conv.weight.ndim
        perm = (0, *range(2, nd), 1)
        w, b = self._pair(conv, norm, perm)
        return w, b, int(conv.stride[0]), int(conv.padding[0])

    def basic(self, m: Any) -> Conv:  # noqa: ANN401 - a vendored `BasicConv` (conv, bn, relu flags)
        """`BasicConv` (2-D or 3-D)."""
        return self.conv(m.conv, _norm(m))

    def deconv(self, conv: Any, norm: Any = None) -> Conv:  # noqa: ANN401
        """A transposed 2-D convolution: weight `[Cout, kh, kw, Cin]`."""
        w, b = self._pair(conv, norm, (1, 2, 3, 0), axis=1)
        return w, b, int(conv.stride[0]), int(conv.padding[0])

    def deconv3(self, m: Any) -> tuple[mx.array, mx.array, bool]:  # noqa: ANN401
        """A transposed 3-D `BasicConv`: weight `[Cin, Cout, kd, kh, kw]`, bias, activation flag."""
        w, b = self._pair(m.conv, _norm(m), (0, 1, 2, 3, 4), axis=1)
        return w, b, m.relu

    def cb(self, seq: Any) -> Conv:  # noqa: ANN401
        """A `convbn(...)` Sequential (optionally followed by its ReLU in a Sequential): batch norm folded."""
        pair = _cb(seq)
        return self.conv(pair[0], pair[1])

    def dilated(self, seq: Any) -> Dilated:  # noqa: ANN401
        """`cb` of a 2-D `convbn` plus its dilation."""
        pair = _cb(seq)
        return (*self.conv(pair[0], pair[1]), int(pair[0].dilation[0]))

    def residual(self, b: Any) -> tuple[Dilated, Dilated, Dilated | None]:  # noqa: ANN401
        """A BasicBlock (conv1 + ReLU, conv2, optional 1 x 1 downsample); no ReLU after the add."""
        down = None if b.downsample is None else (*self.conv(b.downsample[0], b.downsample[1]), 1)
        return self.dilated(b.conv1), self.dilated(b.conv2), down

    def hourglass3(self, h: Any) -> dict[str, Any]:  # noqa: ANN401
        """The classic 3-D hourglass (PSMNet / GwcNet): conv1-4 `cb`, conv5 / 6 transposed, `redir*` if present."""
        out: dict[str, Any] = {k: self.cb(getattr(h, k)) for k in ("conv1", "conv2", "conv3", "conv4")}
        for k in ("conv5", "conv6"):
            seq = getattr(h, k)
            out[k] = self.deconv3(SimpleNamespace(conv=seq[0], bn=seq[1], use_bn=True, relu=False))
        for k in ("redir1", "redir2"):
            if hasattr(h, k):
                out[k] = self.cb(getattr(h, k))
        return out

    def conv2x(self, m: Any) -> tuple[Conv, Conv]:  # noqa: ANN401
        """`Conv2x` with a transposed convolution: (deconv, merge convolution)."""
        return self.deconv(m.conv1.conv, m.conv1.bn), self.basic(m.conv2)

    def stem(self, seq: Any) -> tuple[Conv, Conv]:  # noqa: ANN401
        """`BasicConv -> Conv2d -> BatchNorm2d -> ReLU`."""
        return self.basic(seq[0]), self.conv(seq[1], seq[2])

    def att(self, m: Any) -> tuple[Conv, Conv]:  # noqa: ANN401
        """`channelAtt`'s image branch."""
        return self.basic(m.im_att[0]), self.conv(m.im_att[1])

    def dw(self, conv: Any, norm: Any) -> tuple[mx.array, mx.array, int]:  # noqa: ANN401
        """A depthwise convolution: weight `[kh, kw, C]`, bias, stride."""
        fold = functools.cache(lambda: folded(conv, norm))
        c, _, kh, kw = (int(n) for n in conv.weight.shape)
        return (
            self.a((kh, kw, c), lambda: fold()[0][:, 0].transpose(1, 2, 0)),
            self.a((c,), lambda: fold()[1]),
            int(conv.stride[0]),
        )

    def block(self, m: Any) -> tuple[Any, ...]:  # noqa: ANN401
        """A MobileNetV2 block: (expand or None, depthwise, project, skip)."""
        if hasattr(m, "conv_pwl"):
            return self.conv(m.conv_pw, m.bn1), self.dw(m.conv_dw, m.bn2), self.conv(m.conv_pwl, m.bn3), m.has_skip
        return None, self.dw(m.conv_dw, m.bn1), self.conv(m.conv_pw, m.bn2), m.has_skip


def mobile(x: mx.array, blocks: list[tuple[Any, ...]], conv: Callable[[mx.array, Conv], mx.array]) -> mx.array:
    """A run of MobileNetV2 blocks (`Weights.block`); `conv(x, c)` applies a 1 x 1 convolution."""
    for expand, (w, b, stride), project, skip in blocks:
        y = x if expand is None else relu6(conv(x, expand))
        y = relu6(depthwise(y, w, b, (stride, stride), (1, 1), (1, 1)))
        y = conv(y, project)
        x = x + y if skip else y
    return x


_MIN_STRIPS = 2
_IM2COL_MAX = 1 << 32  # bytes of the implicit im2col matrix above which a convolution runs in row strips


def conv2d(x: mx.array, c: Dilated) -> mx.array:
    """A 2-D convolution of `Weights.dilated` (NHWC)."""
    w, b, stride, padding, dilation = c
    n, h, wd, ci = x.shape
    kh = w.shape[1]
    # The Metal convolution lowers to an im2col matrix of `n h w kh kw ci` elements.
    cols = n * h * wd * kh * w.shape[2] * ci * x.dtype.size // max(stride * stride, 1)
    strips = _strips_for(cols, h)
    if strips < _MIN_STRIPS or dilation != 1 or 2 * padding != kh - 1:
        return mx.conv2d(x, w, stride=stride, padding=padding, dilation=dilation) + b
    y = _by_rows(x, 1, kh, stride, padding, strips, lambda xs, p: mx.conv2d(xs, w, stride=stride, padding=(p, padding)))
    return y + b


def conv3d(x: mx.array, c: Conv, *, act: bool = True) -> mx.array:
    """A 3-D convolution of `Weights.conv` (NDHWC), ReLU after it unless `act` is False."""
    w, b, stride, padding = c
    n, d, h, wd, ci = x.shape
    kh = w.shape[2]
    if _wino3d_ok(x, w, stride, padding):
        from fastforks.kernels.conv_mlx import ops as conv_ops  # noqa: PLC0415

        return conv_ops.conv3d(x, _wino3d_weights(w, x.dtype), b.astype(x.dtype), act=1 if act else 0)
    cols = n * d * h * wd * kh * w.shape[1] * w.shape[3] * ci * x.dtype.size // (stride**3)
    strips = _strips_for(cols, h)
    if strips < _MIN_STRIPS or 2 * padding != kh - 1:
        y = mx.conv3d(x, w, stride=stride, padding=padding) + b
        return relu(y) if act else y
    y = _by_rows(
        x, 2, kh, stride, padding, strips, lambda xs, p: mx.conv3d(xs, w, stride=stride, padding=(padding, p, padding))
    )
    y = y + b
    return relu(y) if act else y


_WINO3D_CAP = 640 << 20  # bytes of transformed activations one volume layer may use (the cost volumes are large)
_WINO3D = ThreadDict()  # id of a constant weight -> (weight, its Winograd form)


def _wino3d_ok(x: mx.array, w: mx.array, stride: int, padding: int) -> bool:
    """Whether the Winograd 3x3x3 kernel takes this float16 convolution (stride 1, pad 1, dense, even channels)."""
    if os.environ.get("FF_NO_WINO3D") or x.dtype != mx.float16 or stride != 1 or padding != 1:
        return False
    if tuple(w.shape[1:4]) != (3, 3, 3) or w.shape[4] != x.shape[4]:
        return False
    from fastforks.kernels.conv_mlx import ops as conv_ops  # noqa: PLC0415

    return conv_ops.supported3d(tuple(x.shape), w.shape[0], x.dtype.size, _WINO3D_CAP)


def _wino3d_weights(w: mx.array, dtype: mx.Dtype) -> mx.array:
    """The stacked-tap Winograd weights of the constant `[O, 3, 3, 3, I]` kernel `w` (made once)."""
    hit = _WINO3D.get(id(w))
    if hit is None:
        from fastforks.kernels.conv_mlx import ops as conv_ops  # noqa: PLC0415

        hit = _WINO3D[id(w)] = (w, conv_ops.weights3d(w, 4, dtype))
    return hit[1]


def _strips_for(cols: int, rows: int) -> int:
    """How many row strips keep an im2col matrix of `cols` bytes under `_IM2COL_MAX` (1: no strips; only when eager)."""
    return min(-(-cols // _IM2COL_MAX), rows // 8) if mlx_strips.EAGER_STRIPS else 1


def _by_rows(  # noqa: PLR0913 - the geometry of one strided "same" convolution
    x: mx.array, axis: int, k: int, stride: int, padding: int, strips: int, conv: Callable[[mx.array, int], mx.array]
) -> mx.array:
    """`conv(x_rows, row_padding)` over `strips` bands of the output rows, each evaluated (when eager) before the next.

    A band reads its input rows plus the halo; only the bands at the image border get the zero rows (`row_padding` 0
    otherwise), so the input is never copied whole.
    """
    h = x.shape[axis]
    rows = (h + 2 * padding - k) // stride + 1
    step = -(-rows // strips)
    outs = []
    for o0 in range(0, rows, step):
        o1 = min(o0 + step, rows)
        lo, hi = o0 * stride - padding, (o1 - 1) * stride + k - padding  # input rows [lo, hi), possibly outside [0, h)
        band = x[(slice(None),) * axis + (slice(max(lo, 0), min(hi, h)),)]
        pads = [(0, 0)] * x.ndim
        pads[axis] = (max(-lo, 0), max(hi - h, 0))
        if pads[axis] != (0, 0):
            band = mx.pad(band, pads)
        outs.append(mlx_strips.strip(conv(band, 0)))
    return mx.concatenate(outs, axis=axis)


def deconv3d(x: mx.array, up: tuple[mx.array, mx.array, bool]) -> mx.array:
    """A stride-2 transposed 3-D convolution (`Weights.deconv3`; kernel 3, padding 1, output padding 1)."""
    w, b, _ = up
    y = _conv_transpose3d_phases(x, w, (2, 2, 2), (1, 1, 1), (1, 1, 1))
    if y is None:  # pragma: no cover - the pair is padded to 32s, every volume level halves exactly
        msg = f"MLX stereo port: the cost volume {tuple(x.shape[1:4])} does not halve evenly"
        raise ValueError(msg)
    return y + b


def resnet(x: mx.array, first: list[Dilated], layers: list[list[Any]]) -> list[mx.array]:
    """The GwcNet / PSMNet feature trunk (`firstconv`, `layer1-4`): the output of each layer, NHWC."""
    for c in first:
        x = relu(conv2d(x, c))
    outs = []
    for blocks in layers:
        for c1, c2, down in blocks:
            y = conv2d(relu(conv2d(x, c1)), c2)
            x = y + (x if down is None else conv2d(x, down))
        outs.append(x)
    return outs


def concat_volume(left: mx.array, right: mx.array, depth: int) -> mx.array:
    """Upstream's `build_concat_volume`: `[1, D, H, W, 2C]` of `[1, H, W, C]` features (left kept where `x >= d`)."""
    wd = left.shape[2]
    rp = mx.pad(right, [(0, 0), (0, 0), (depth, 0), (0, 0)])
    # one comparison of two arrays: `x >= i` with a Python int `i` in the loop is written into the fused kernel's
    # source, one Metal library per disparity (48 for gwcnet-gc, 0.25 s each on a first-ever call)
    kept = (mx.arange(wd)[None, :] >= mx.arange(depth)[:, None])[:, None, :, None]  # `[D, 1, W, 1]`
    zero = mx.zeros((), left.dtype)
    slabs = [
        mx.concatenate([mx.where(kept[i], left[0], zero), rp[0, :, depth - i : depth - i + wd]], axis=-1)
        for i in range(depth)
    ]
    return mx.stack(slabs)[None]
