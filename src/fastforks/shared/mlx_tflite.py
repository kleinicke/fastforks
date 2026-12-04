"""A parsed TFLite graph (`fastforks.shared.tflite`) on Apple MLX, hand-written: the MediaPipe graphs' operators.

The same operator set as `TfliteNet`, executed on NHWC arrays (TFLite's own layout, so nothing is permuted around
RESHAPE / CONCATENATION / MEAN): MLX convolutions with TensorFlow's SAME padding, `graph_mlx`'s depthwise kernel,
pooling as one reshape-reduce, bilinear resizes as a matrix product per axis. The constants are the file's float16 /
float32 arrays in the run dtype (`DEQUANTIZE` of a constant is folded away, as in `TfliteNet`); the operators
that produce the graph's outputs (the landmark and presence heads) run in float32. The call takes and returns
what `TfliteNet` does: `[B, C, H, W]` tensors in, the outputs in file order (4-D ones as `[B, C, H, W]`) out, as
float32 CPU tensors.
"""

# ruff: noqa: PLR2004, D107 - the operator table
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx
from fastforks.kernels.graph_mlx import ops
from fastforks.shared import mlx_bilinear
from fastforks.shared import tflite_parse as tf
from fastforks.shared.liveness import release_after

if TYPE_CHECKING:
    import torch

__all__ = ["MlxTfliteNet"]


def _act(x: mx.array, kind: int) -> mx.array:
    """TFLite fused activation: 0 none, 1 RELU, 2 RELU_N1_TO_1, 3 RELU6."""
    if kind == 1:
        return mx.maximum(x, 0)
    if kind == 2:
        return mx.clip(x, -1, 1)
    if kind == 3:
        return mx.clip(x, 0, 6)
    return x


def _pad_axes(x: mx.array, py: tuple[int, int], px: tuple[int, int], value: float = 0.0) -> mx.array:
    if py == (0, 0) and px == (0, 0):
        return x
    return mx.pad(x, [(0, 0), py, px, (0, 0)], constant_values=value)


def _pool(x: mx.array, size: tuple[int, int], stride: tuple[int, int], *, mx_op: bool) -> mx.array:
    """Max (`mx_op`) or mean pooling of the NHWC map `x` with a window equal to its stride."""
    (kh, kw), (sh, sw) = size, stride
    if (kh, kw) != (sh, sw):
        msg = f"pooling with a {kh}x{kw} window at stride {sh}x{sw} is not supported"
        raise NotImplementedError(msg)
    n, h, w, c = x.shape
    x = x[:, : h // kh * kh, : w // kw * kw]
    x = x.reshape(n, h // kh, kh, w // kw, kw, c)
    return x.max(axis=(2, 4)) if mx_op else x.mean(axis=(2, 4))


class MlxTfliteNet:
    """The operators of a parsed graph on MLX, compiled per input shape; `dtype` is the run dtype's name."""

    def __init__(self, graph: tf.Graph, dtype: str) -> None:
        self.graph = graph
        self.dtype = getattr(mx, dtype)
        self._dequant: dict[int, int] = {}  # DEQUANTIZE output id -> the constant it widens
        for op in graph.ops:
            if op.code == tf.DEQUANTIZE and op.inputs[0] in graph.consts:
                self._dequant[op.outputs[0]] = op.inputs[0]
        self.ops = [op for op in graph.ops if op.code != tf.DEQUANTIZE or op.inputs[0] not in graph.consts]
        self._release = release_after(((op.inputs, op.outputs) for op in self.ops), set(graph.outputs))
        self.consts: dict[int, mx.array] = {}
        self.ints: dict[int, list[int]] = {}
        for tid, arr in graph.consts.items():
            if arr.dtype in (np.float16, np.float32):
                self.consts[tid] = mx.array(arr.astype(np.float32)).astype(self.dtype)
            else:
                self.ints[tid] = [int(v) for v in arr.reshape(-1)]
        self._cast: dict[tuple[int, mx.Dtype], mx.array] = {}
        self._f32 = set(graph.outputs)  # the heads' ops run in float32
        self._run = mx.compile(self._forward)

    def _c(self, tid: int, dtype: mx.Dtype | None = None) -> mx.array:
        tid = self._dequant.get(tid, tid)
        if dtype is None or dtype == self.dtype:
            return self.consts[tid]
        if (tid, dtype) not in self._cast:
            self._cast[tid, dtype] = self.consts[tid].astype(dtype)
        return self._cast[tid, dtype]

    def arrays(self, x: np.ndarray) -> tuple[np.ndarray, ...]:
        """Run the graph on `x` `[B, C, H, W]`; the outputs as float32 NumPy arrays (4-D ones `[B, C, H, W]`)."""
        xm = mx.array(np.ascontiguousarray(x, np.float32)).transpose(0, 2, 3, 1).astype(self.dtype)
        outs = [o.transpose(0, 3, 1, 2) if o.ndim == 4 else o for o in self._run(xm)]
        mx.eval(outs)
        return tuple(np.array(o, copy=False).astype(np.float32) for o in outs)

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run the graph on `x` `[B, C, H, W]` (any float CPU tensor); the outputs as float32 CPU tensors."""
        import torch  # noqa: PLC0415 - the torch API only

        return tuple(torch.from_numpy(o) for o in self.arrays(x.float().numpy()))

    def _forward(self, x: mx.array) -> tuple[mx.array, ...]:
        g = self.graph
        env: dict[int, mx.array] = {g.inputs[0]: x}
        for op, drop in zip(self.ops, self._release, strict=True):
            out = op.outputs[0]
            env[out] = self._op(op, env, mx.float32 if out in self._f32 else self.dtype)
            for i in drop:  # each value is freed after its last use
                env.pop(i, None)
        return tuple(env[o] for o in g.outputs)

    def _get(self, env: dict[int, mx.array], tid: int, dtype: mx.Dtype) -> mx.array:
        return env[tid].astype(dtype) if tid in env else self._c(tid, dtype)

    def _conv(self, op: tf.Op, x: mx.array, dtype: mx.Dtype) -> mx.array:
        o, ins = op.opts, op.inputs
        assert o is not None  # noqa: S101
        depthwise = op.code == tf.DEPTHWISE_CONV_2D
        w = self._c(ins[1], dtype)  # CONV_2D: [O, kh, kw, I]; depthwise: [1, kh, kw, C * m]
        c = x.shape[-1]
        bias = (
            self._c(ins[2], dtype)
            if len(ins) > 2 and ins[2] >= 0
            else mx.zeros((w.shape[-1] if depthwise else w.shape[0],), dtype)
        )
        same = o.scalar(0, "b") == 0
        sw, sh = o.scalar(1, "i"), o.scalar(2, "i")
        if depthwise:
            act, dw, dh = o.scalar(4, "b"), o.scalar(5, "i", 1), o.scalar(6, "i", 1)
            w = w[0]  # [kh, kw, C * m]
        else:
            act, dw, dh = o.scalar(3, "b"), o.scalar(4, "i", 1), o.scalar(5, "i", 1)
        kh, kw = w.shape[:2] if depthwise else w.shape[1:3]
        py, px = (0, 0), (0, 0)
        if same:
            py, px = tf._same_pad(x.shape[1], kh, sh, dh), tf._same_pad(x.shape[2], kw, sw, dw)  # noqa: SLF001
        symmetric = py[0] == py[1] and px[0] == px[1]
        if not symmetric:
            x, pad = _pad_axes(x, py, px), (0, 0)
        else:
            pad = (py[0], px[0])
        if depthwise and w.shape[-1] == c and c % 4 == 0:
            y = ops.depthwise(x, w, bias, (sh, sw), pad, (dh, dw))
        elif depthwise:
            y = mx.conv2d(x, w.transpose(2, 0, 1)[..., None], (sh, sw), pad, (dh, dw), groups=c) + bias
        else:
            y = mx.conv2d(x, w, (sh, sw), pad, (dh, dw)) + bias
        return _act(y, act)

    def _op(self, op: tf.Op, env: dict[int, mx.array], dtype: mx.Dtype) -> mx.array:  # noqa: C901, PLR0911, PLR0912
        c, o, ins = op.code, op.opts, op.inputs
        if c in (tf.CONV_2D, tf.DEPTHWISE_CONV_2D):
            return self._conv(op, env[ins[0]].astype(dtype), dtype)
        if c in (tf.ADD, tf.MUL):
            a, b = self._get(env, ins[0], dtype), self._get(env, ins[1], dtype)
            y = a + b if c == tf.ADD else a * b
            return _act(y, o.scalar(0, "b") if o is not None else 0)
        if c == tf.PRELU:
            x = env[ins[0]].astype(dtype)
            return mx.where(x >= 0, x, x * self._c(ins[1], dtype).reshape(-1))
        if c == tf.RELU:
            return mx.maximum(env[ins[0]], 0).astype(dtype)
        if c == tf.LOGISTIC:
            return mx.sigmoid(env[ins[0]].astype(dtype))
        if c in (tf.MAX_POOL_2D, tf.AVERAGE_POOL_2D):
            assert o is not None  # noqa: S101
            x = env[ins[0]].astype(dtype)
            same = o.scalar(0, "b") == 0
            sw, sh, fw, fh = (o.scalar(i, "i") for i in (1, 2, 3, 4))
            if same:
                py, px = tf._same_pad(x.shape[1], fh, sh), tf._same_pad(x.shape[2], fw, sw)  # noqa: SLF001
                x = _pad_axes(x, py, px, float("-inf") if c == tf.MAX_POOL_2D else 0.0)
            return _act(_pool(x, (fh, fw), (sh, sw), mx_op=c == tf.MAX_POOL_2D), o.scalar(5, "b"))
        if c == tf.PAD:
            p = self.ints[ins[1]]  # [[n0,n1],[t,b],[l,r],[c0,c1]] in NHWC
            return mx.pad(env[ins[0]].astype(dtype), [(p[0], p[1]), (p[2], p[3]), (p[4], p[5]), (p[6], p[7])])
        if c == tf.RESHAPE:
            x = env[ins[0]].astype(dtype)
            shape = self.ints[ins[1]] if len(ins) > 1 and ins[1] in self.ints else o.ints(0)  # ty: ignore[unresolved-attribute]
            return x.reshape(x.shape[0], *shape[1:])
        if c == tf.CONCATENATION:
            assert o is not None  # noqa: S101
            xs = [self._get(env, i, dtype) for i in ins]
            return _act(mx.concatenate(xs, axis=o.scalar(0, "i") % xs[0].ndim), o.scalar(1, "b"))
        if c == tf.RESIZE_BILINEAR:
            assert o is not None  # noqa: S101
            size = self.ints[ins[1]]
            align = bool(o.scalar(2, "b"))
            return mlx_bilinear.resize(env[ins[0]].astype(dtype), (size[0], size[1]), align_corners=align)
        if c == tf.MEAN:
            return (
                env[ins[0]]
                .astype(dtype)
                .mean(axis=tuple(self.ints[ins[1]]), keepdims=bool(o.scalar(0, "b")) if o is not None else False)
            )
        if c == tf.FULLY_CONNECTED:
            x = env[ins[0]].astype(dtype)
            y = x.reshape(x.shape[0], -1) @ self._c(ins[1], dtype).T
            if len(ins) > 2 and ins[2] >= 0:
                y = y + self._c(ins[2], dtype)
            return _act(y, o.scalar(0, "b") if o else 0)
        msg = f"unsupported TFLite operator {c}"
        raise NotImplementedError(msg)
