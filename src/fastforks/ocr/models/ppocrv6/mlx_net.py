"""The PP-OCRv6 networks on Apple MLX, hand-written: an interpreter for the re-parameterised programs' operators.

`net.Program` reads the Paddle inference program (a straight line of convolution, activation, reshape and attention
operators) and keeps the parameters; `Program` here runs the same operators on MLX arrays, in NHWC. Every
four-dimensional value carries a flag that says whether its array is the logical NCHW tensor or its NHWC transpose;
convolutions, pooling, resizes, the activations, the adds and the channel concatenations stay NHWC, anything else
(reshape, squeeze, attention)
takes the logical layout first. What the build can compute is computed once: operators that depend on parameters only
(`assign`, `unsqueeze` of a weight) are folded with the torch operators, every batch norm after a convolution goes into
its weights (`mlx_conv.Conv`), a batch norm elsewhere becomes one scale and shift. The shape operators (`shape64`,
`slice`, `stack`) run on numpy arrays at trace time. The program is compiled per input shape (`sized_compile`: only the
last few are kept).
"""

# ruff: noqa: ANN401 - the operators take the program's mixed arguments
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx, sized_compile
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_conv as mc
from fastforks.shared.liveness import release_after
from fastforks.shared.swin_sr import mlx_net as swin

from .prog import Arr

if TYPE_CHECKING:
    from collections.abc import Callable

    from . import prog as tnet

__all__ = ["LAYOUT", "SOURCES", "Program"]

LAYOUT = "ppocrv6-v1"
SOURCES = (Path(__file__), Path(mc.__file__), Path(__file__).with_name("prog.py"))

_NHWC = (0, 2, 3, 1)  # NCHW -> NHWC
_NCHW = (0, 3, 1, 2)
_AXIS = {0: 0, 1: 3, 2: 1, 3: 2}  # the NHWC array axis of a logical NCHW axis
_CONV = {"conv2d", "depthwise_conv2d"}

_T = tuple[mx.array, bool]  # (array, whether it is the NHWC transpose of a logical NCHW tensor)


def _nchw(v: _T) -> mx.array:
    a, nhwc = v
    return a.transpose(*_NCHW) if nhwc else a


def _nhwc(v: _T) -> mx.array:
    a, nhwc = v
    return a if nhwc else a.transpose(*_NHWC)


def _same(n: int, k: int, s: int, d: int = 1) -> tuple[int, int]:
    """Paddle's SAME padding along one axis: the larger half of an odd total goes after."""
    total = max((-(-n // s) - 1) * s + (k - 1) * d + 1 - n, 0)
    return total // 2, total - total // 2


def _pad2(p: list[int]) -> tuple[int, int]:
    return (p[0], p[1]) if len(p) == 2 else (p[0], p[2])  # noqa: PLR2004


def _mean(x: mx.array, axes: tuple[int, ...], *, keepdims: bool) -> mx.array:
    """The mean over `axes`, summed in float32 (a float16 sum over a feature map overflows).

    `x.mean` bit for bit, but the reciprocal count is an array: `mx.compile` writes a scalar constant into the Metal
    source it generates, so a count that follows the image size compiled a new pipeline (0.2 s) for every new size.
    """
    total = x.astype(mx.float32).sum(axis=axes, keepdims=True)
    count = x.size // total.size
    y = (total * mx.full(total.shape, 1.0 / count, mx.float32)).astype(x.dtype)
    return y if keepdims else y.squeeze(axes)


def _gelu(x: mx.array, *, approximate: bool) -> mx.array:
    if approximate:
        return mx.fast.gelu_approx(x) if hasattr(mx.fast, "gelu_approx") else _tanh_gelu(x)
    return swin.gelu(x)


def _tanh_gelu(x: mx.array) -> mx.array:
    y = x.astype(mx.float32)
    return (0.5 * y * (1 + mx.tanh(0.7978845608028654 * (y + 0.044715 * y**3)))).astype(x.dtype)


def _bn_affine(bn: list[Any], eps: float) -> tuple[np.ndarray, np.ndarray]:
    """The scale and shift of an eval-mode batch norm (`mean`, `var`, `weight`, `bias` torch tensors)."""
    mean, var, w, b = (t.detach().double().numpy().reshape(-1) for t in bn)
    k = w / np.sqrt(var + eps)
    return k, b - mean * k


class Program:
    """The operators of a `net.Program` on MLX in `dtype` (a name): `[B, H, W, C]` float32 in -> its output, float32."""

    def __init__(self, prog: tnet.Program, dtype: str) -> None:
        """Fold the constants and the batch norms of `prog`'s operators and keep the parameters as MLX arrays."""
        self.dtype = getattr(mx, dtype)
        self.input_id, self.output_id = prog.input_id, prog.output_id
        ops = getattr(prog, "OPS", None) or _torch_ops()
        known: dict[int, Any] = {pid: getattr(prog, n) for pid, n in prog.bufs.items()}
        known.update(prog.consts)
        steps = []
        for name, ins, attrs, outs in prog.steps:
            if all(i in known for i in ins):
                known[outs[0]] = ops[name](*[known[i] for i in ins], **attrs)
            else:
                steps.append((name, ins, attrs, outs))
        uses: dict[int, int] = {}
        for _, ins, _, _ in steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        self.steps: list[tuple[Callable[..., Any], list[int], int]] = []
        self.consts: dict[int, Any] = {}
        k = 0
        while k < len(steps):
            name, ins, attrs, outs = steps[k]
            nxt = steps[k + 1] if k + 1 < len(steps) else None
            fuse = (
                name in _CONV
                and nxt is not None
                and nxt[0] == "batch_norm_"
                and nxt[1][0] == outs[0]
                and uses[outs[0]] == 1
                and all(i in known for i in nxt[1][1:])
            )
            if name in _CONV:
                bn = (nxt, known) if fuse else None
                fn = self._conv(known, ins, attrs, bn)
                self.steps.append((fn, [ins[0]], nxt[3][0] if fuse else outs[0]))
                k += 2 if fuse else 1
                continue
            fn, run_ins = self._op(name, known, ins, attrs)
            self.steps.append((fn, run_ins, outs[0]))
            k += 1
        for i, v in known.items():
            if isinstance(v, np.ndarray) or v is None or isinstance(v, list | tuple | int | float):
                self.consts[i] = v
            elif hasattr(v, "numel"):
                self.consts[i] = v.detach().numpy() if not v.is_floating_point() else self._const(v)
        mx.eval([c[0] for c in self.consts.values() if isinstance(c, tuple)])
        self._release = release_after(((ins, (out,)) for _, ins, out in self.steps), {self.output_id})
        self._run = sized_compile(self._forward)

    def _const(self, t: Any) -> _T:
        return swin.arr(t, self.dtype), False

    # ---- build: one callable per operator, taking the values of its (runtime) inputs -----------------------------
    def _conv(self, known: dict[int, Any], ins: list[int], attrs: dict[str, Any], bn: Any) -> Callable[..., _T]:
        w = known[ins[1]]
        bias = known[ins[2]].reshape(-1) if len(ins) > 2 else None  # noqa: PLR2004
        strides, dil, groups = tuple(attrs["strides"]), tuple(attrs["dilations"]), int(attrs["groups"])
        same = attrs["padding_algorithm"] == "SAME"
        if not same and attrs["padding_algorithm"] != "EXPLICIT":
            msg = f"conv padding {attrs['padding_algorithm']}"
            raise NotImplementedError(msg)
        pad = (0, 0) if same else _pad2(attrs["paddings"])
        bnl = None
        if bn is not None:
            (_, bins, battrs, _), kn = bn
            scale, shift = _bn_affine([kn[i] for i in bins[1:3]] + [kn[bins[3]], kn[bins[4]]], battrs["epsilon"])
            bnl = SimpleNamespace(
                running_mean=_torch(np.zeros_like(scale)),
                running_var=_torch(np.ones_like(scale)),
                weight=_torch(scale),
                bias=_torch(shift),
                eps=0.0,
            )
        layer = SimpleNamespace(weight=w, bias=bias, stride=strides, padding=pad, dilation=dil, groups=groups)
        conv = mc.Conv(layer, self.dtype, bn=bnl)
        kh, kw = conv.w.shape[1:3]

        def run(x: _T) -> _T:
            a = _nhwc(x)
            if same:
                py, px = _same(a.shape[1], kh, strides[0], dil[0]), _same(a.shape[2], kw, strides[1], dil[1])
                if py[0] == py[1] and px[0] == px[1]:
                    conv.padding = (py[0], px[0])
                else:
                    a = mx.pad(a, [(0, 0), py, px, (0, 0)])
                    conv.padding = (0, 0)
            return conv(a.astype(self.dtype)), True

        return run

    def _op(self, name: str, known: dict[int, Any], ins: list[int], attrs: dict[str, Any]) -> tuple[Any, list[int]]:  # noqa: C901, PLR0911, PLR0912, PLR0915
        dt = self.dtype
        if name == "batch_norm_":
            scale, shift = _bn_affine([known[i] for i in ins[1:3]] + [known[ins[3]], known[ins[4]]], attrs["epsilon"])
            gain = swin.derived(scale.shape, dt, lambda: scale)  # read through the conversion cache
            offset = swin.derived(shift.shape, dt, lambda: shift)

            def bn(x: _T) -> _T:
                a, nhwc = x
                shape = (-1,) if nhwc else (1, -1) + (1,) * (a.ndim - 2)
                return a * gain.reshape(shape) + offset.reshape(shape), nhwc

            return bn, [ins[0]]
        if name in ("relu", "sigmoid", "swish", "hardswish", "hardsigmoid", "gelu"):
            act = _ACT[name](attrs)
            return (lambda x: (act(x[0]), x[1])), [ins[0]]
        if name in ("add", "multiply"):
            op = mx.add if name == "add" else mx.multiply

            def binary(a: _T, b: _T) -> _T:
                (x, hx), (y, hy) = a, b
                if hx != hy and x.ndim == y.ndim == 4:  # noqa: PLR2004
                    return op(_nhwc(a), _nhwc(b)), True
                return op(x, y), hx or hy

            return binary, ins
        if name == "mean":
            axes, keep = [int(v) for v in np.asarray(known[ins[1]]).reshape(-1)], bool(attrs["keepdim"])

            def mean(x: _T) -> _T:
                if x[1] and keep:
                    return _mean(x[0], tuple(_AXIS[a] for a in axes), keepdims=True), True
                return _mean(_nchw(x), tuple(axes), keepdims=keep), False

            return mean, [ins[0]]
        if name == "pool2d":
            return self._pool(known, ins, attrs), [ins[0]]
        if name == "nearest_interp":
            scale = attrs["scale"]
            f = int(scale[0])
            if attrs["out_h"] > 0 or any(float(s) != f for s in scale):
                msg = "nearest_interp to a size or by a fractional scale"
                raise NotImplementedError(msg)

            def up(x: _T) -> _T:
                a = _nhwc(x)
                n, h, w, c = a.shape
                y = mx.broadcast_to(a[:, :, None, :, None, :], (n, h, f, w, f, c))
                return y.reshape(n, h * f, w * f, c), True

            return up, [ins[0]]
        if name == "conv2d_transpose":
            return self._deconv(known, ins, attrs), [ins[0]]
        if name == "concat":
            axis = int(np.asarray(known[ins[1]]).reshape(-1)[0]) if len(ins) > 1 else int(attrs.get("axis", 0))

            def concat(xs: list[_T]) -> _T:
                if any(v[1] for v in xs) and all(v[0].ndim == 4 for v in xs):  # noqa: PLR2004
                    return mx.concatenate([_nhwc(v) for v in xs], axis=_AXIS[axis % 4]), True
                return mx.concatenate([v[0] for v in xs], axis=axis), False

            return concat, [ins[0]]
        if name == "combine":
            return (lambda *xs: list(xs)), ins
        if name in ("dropout", "assign"):
            return (lambda x, *_: x), [ins[0]]
        if name == "squeeze":
            axes = [int(v) for v in np.asarray(known[ins[1]]).reshape(-1)]

            def squeeze(x: _T) -> _T:
                a = _nchw(x)
                drop = {v % a.ndim for v in axes}
                return a.reshape([d for i, d in enumerate(a.shape) if i not in drop]), False

            return squeeze, [ins[0]]
        if name == "unsqueeze":
            axes = sorted(int(v) for v in np.asarray(known[ins[1]]).reshape(-1))

            def unsqueeze(x: _T) -> _T:
                a = _nchw(x)
                for v in axes:
                    a = mx.expand_dims(a, v)
                return a, False

            return unsqueeze, [ins[0]]
        if name == "transpose":
            perm = tuple(attrs["perm"])
            return (lambda x: (_nchw(x).transpose(*perm), False)), [ins[0]]
        if name == "flatten":
            lo, hi = attrs["start_axis"], attrs["stop_axis"]

            def flatten(x: _T) -> _T:
                a = _nchw(x)
                hi_ = hi % a.ndim
                return a.reshape(*a.shape[:lo], -1, *a.shape[hi_ + 1 :]), False

            return flatten, [ins[0]]
        if name == "reshape":

            def reshape(x: _T, shape: Any) -> _T:
                a = _nchw(x)
                dims = [int(v) for v in np.asarray(shape).reshape(-1)]
                return a.reshape([a.shape[i] if d == 0 else d for i, d in enumerate(dims)]), False

            return reshape, ins
        if name == "layer_norm":
            w, b = known[ins[1]], known[ins[2]]
            wm, bm = swin.arr(w, dt), swin.arr(b, dt)
            eps = float(attrs["epsilon"])
            if attrs["begin_norm_axis"] not in (-1, 2):
                msg = "layer_norm over more than the last axis"
                raise NotImplementedError(msg)
            return (lambda x: (auto_layer_norm(x[0], wm, bm, eps), False)), [ins[0]]
        if name == "matmul":
            tx, ty = attrs["transpose_x"], attrs["transpose_y"]

            def matmul(a: _T, b: _T) -> _T:
                x, y = a[0], b[0]
                x = x.swapaxes(-1, -2) if tx else x
                y = y.swapaxes(-1, -2) if ty else y
                return x @ y, False

            return matmul, ins
        if name == "softmax":
            axis = int(attrs["axis"])
            return (lambda x: (mx.softmax(x[0], axis=axis, precise=True), False)), [ins[0]]
        if name == "scale":
            s = float(np.asarray(known[ins[1]]).reshape(-1)[0]) if ins[1] in known else float(attrs["scale"])
            bias, after = float(attrs["bias"]), bool(attrs["bias_after_scale"])
            return (lambda x: ((x[0] * s + bias) if after else ((x[0] + bias) * s), x[1])), [ins[0]]
        if name == "shape64":
            return (lambda x: np.array(_nchw(x).shape, dtype=np.int64)), [ins[0]]
        if name == "slice":
            starts, ends = (np.asarray(known[i]).reshape(-1).tolist() for i in ins[1:3])
            axes, drop = attrs["axes"], attrs["decrease_axis"]

            def slc(x: Any) -> Any:
                a = x if isinstance(x, np.ndarray) else _nchw(x)
                idx = [slice(None)] * a.ndim
                for ax, s, e in zip(axes, starts, ends, strict=True):
                    idx[ax] = slice(s, e)
                out = a[tuple(idx)]
                for ax in sorted(drop, reverse=True):
                    out = out.squeeze(ax) if isinstance(out, np.ndarray) else mx.squeeze(out, ax)
                return out if isinstance(out, np.ndarray) else (out, False)

            return slc, [ins[0]]
        if name == "stack":
            axis = attrs["axis"]
            return (lambda xs: np.stack([np.asarray(v) for v in xs], axis=axis)), [ins[0]]
        msg = f"unsupported Paddle operator {name!r}"
        raise NotImplementedError(msg)

    def _pool(self, known: dict[int, Any], ins: list[int], attrs: dict[str, Any]) -> Callable[[_T], _T]:
        kernel = [int(v) for v in np.asarray(known[ins[1]]).reshape(-1)]
        strides, kind = tuple(attrs["strides"]), attrs["pooling_type"]
        if attrs["adaptive"] and kind == "avg" and kernel == [1, 1]:
            return lambda x: (_mean(_nhwc(x), (1, 2), keepdims=True), True)
        if attrs["adaptive"] or attrs["global_pooling"] or attrs["ceil_mode"]:
            msg = "pool2d variant"
            raise NotImplementedError(msg)
        same = attrs["padding_algorithm"] == "SAME"
        pad = _pad2(attrs["paddings"])
        kh, kw = kernel
        if kind == "avg" and (pad != (0, 0) or same or strides != tuple(kernel)):
            msg = "average pooling other than a window equal to its stride"
            raise NotImplementedError(msg)

        def pool(x: _T) -> _T:
            a = _nhwc(x)
            if same:
                py, px = _same(a.shape[1], kh, strides[0]), _same(a.shape[2], kw, strides[1])
            else:
                py, px = (pad[0], pad[0]), (pad[1], pad[1])
            if py != (0, 0) or px != (0, 0):
                a = mx.pad(a, [(0, 0), py, px, (0, 0)], constant_values=float("-inf"))
            n, h, w, c = a.shape
            if kind == "avg":
                a = a[:, : h // kh * kh, : w // kw * kw]
                return a.reshape(n, h // kh, kh, w // kw, kw, c).mean(axis=(2, 4)), True
            oh, ow = (h - kh) // strides[0] + 1, (w - kw) // strides[1] + 1
            out = None
            for i in range(kh):
                for j in range(kw):
                    t = a[
                        :,
                        i : i + (oh - 1) * strides[0] + 1 : strides[0],
                        j : j + (ow - 1) * strides[1] + 1 : strides[1],
                    ]
                    out = t if out is None else mx.maximum(out, t)
            assert out is not None  # noqa: S101
            return out, True

        return pool

    def _deconv(self, known: dict[int, Any], ins: list[int], attrs: dict[str, Any]) -> Callable[[_T], _T]:
        w = known[ins[1]]  # [ci, co, kh, kw]
        ci, co, kh, kw = (int(n) for n in w.shape)
        if (kh, kw) != (2, 2) or tuple(attrs["strides"]) != (2, 2) or attrs["groups"] != 1 or any(attrs["paddings"]):
            msg = "conv2d_transpose other than 2 x 2 at stride 2"
            raise NotImplementedError(msg)
        wm = swin.derived(
            (ci, 4 * co), self.dtype, lambda: w.detach().double().numpy().transpose(0, 2, 3, 1).reshape(ci, 4 * co)
        )

        def deconv(x: _T) -> _T:
            a = _nhwc(x).astype(self.dtype)
            n, h, wd, _ = a.shape
            y = swin.dense(a, wm, None).reshape(n, h, wd, 2, 2, co)
            return y.transpose(0, 1, 3, 2, 4, 5).reshape(n, 2 * h, 2 * wd, co), True

        return deconv

    # ---- run -------------------------------------------------------------------------------------------------
    def _forward(self, x: mx.array) -> mx.array:
        env: dict[int, Any] = dict(self.consts)
        env[self.input_id] = (x, True)
        for (fn, ins, out), drop in zip(self.steps, self._release, strict=True):
            env[out] = fn(*[env[i] for i in ins])
            for i in drop:  # each value is freed after its last use
                env.pop(i, None)
        y = env[self.output_id]
        return _nchw(y).astype(mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        """Run on the NHWC float32 array `x`: the program's output as a float32 array in its own layout."""
        with mc.mode():
            return self._run(x.astype(self.dtype))


def _torch(a: np.ndarray) -> Any:
    return Arr(a)  # the batch norm's arrays, read as `detach().double().numpy()`


def _torch_ops() -> dict[str, Callable[..., Any]]:
    from . import net as tnet  # noqa: PLC0415 - imports torch: the torch program's operators

    return tnet._OPS  # noqa: SLF001


_ACT: dict[str, Callable[[dict[str, Any]], Callable[[mx.array], mx.array]]] = {
    "relu": lambda _: lambda x: mx.maximum(x, 0),
    "sigmoid": lambda _: mx.sigmoid,
    "swish": lambda _: lambda x: x * mx.sigmoid(x),
    "hardswish": lambda _: lambda x: x * mx.clip(x + 3, 0, 6) * (1 / 6),
    "hardsigmoid": lambda a: lambda x: mx.clip(x * a["slope"] + a["offset"], 0, 1),
    "gelu": lambda a: lambda x: _gelu(x, approximate=bool(a["approximate"])),
}
