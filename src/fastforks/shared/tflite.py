"""TFLite flatbuffers as plain PyTorch: a reader of the `.tflite` file and a float network that runs its operators.

No TensorFlow / LiteRT dependency: the file is parsed here (flatbuffer tables by vtable slot, the schema's field
numbers) and its operators are executed with `torch.nn.functional` on NCHW tensors. Supports the operators of the
MediaPipe face / hand graphs (conv, depthwise conv, pooling, add / mul, PRELU / RELU / LOGISTIC, PAD, RESHAPE,
CONCATENATION, RESIZE_BILINEAR, MEAN, FULLY_CONNECTED, DEQUANTIZE of constant float16 weights).

TFLite is NHWC; here 4-D activations are NCHW and are permuted to NHWC only around RESHAPE (so the flattened order is
the file's) and by the axis / padding maps of CONCATENATION and PAD.
"""

# ruff: noqa: PLR2004, PLR0915, D107
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fastforks.shared.liveness import release_after
from fastforks.shared.tflite_parse import (
    ADD,
    AVERAGE_POOL_2D,
    CONCATENATION,
    CONV_2D,
    DEPTHWISE_CONV_2D,
    DEQUANTIZE,
    FULLY_CONNECTED,
    LOGISTIC,
    MAX_POOL_2D,
    MEAN,
    MUL,
    PAD,
    PRELU,
    RELU,
    RESHAPE,
    RESIZE_BILINEAR,
    Graph,
    Op,
    _nhwc_axis,
    _same_pad,
    parse,
)

__all__ = ["TfliteNet", "parse"]


def _act(x: torch.Tensor, kind: int) -> torch.Tensor:
    """TFLite fused activation: 0 none, 1 RELU, 2 RELU_N1_TO_1, 3 RELU6."""
    if kind == 1:
        return F.relu(x)
    if kind == 2:
        return x.clamp(-1, 1)
    if kind == 3:
        return x.clamp(0, 6)
    return x


MAX_GRAPHS = 4  # captured input shapes per network


class TfliteNet(nn.Module):
    """The operators of a parsed graph, run on NCHW input; constants are float32 buffers (cast with `.to`)."""

    def __init__(self, graph: Graph) -> None:
        super().__init__()
        self.graph = graph
        self.consts = nn.ParameterDict()
        self._dequant: dict[int, int] = {}  # DEQUANTIZE output id -> the constant it widens
        for op in graph.ops:
            if op.code == DEQUANTIZE and op.inputs[0] in graph.consts:
                self._dequant[op.outputs[0]] = op.inputs[0]
        self.ops = [op for op in graph.ops if op.code != DEQUANTIZE or op.inputs[0] not in graph.consts]
        self._release = release_after(((op.inputs, op.outputs) for op in self.ops), set(graph.outputs))
        for op in self.ops:
            if op.opts is not None:
                op.opts.prefetch()
        for tid, arr in graph.consts.items():
            if arr.dtype in (np.float16, np.float32):
                self.consts[str(tid)] = nn.Parameter(torch.from_numpy(arr.astype(np.float32)), requires_grad=False)
        # integer constants (pads, axes, sizes, shapes) as Python lists, read once: forward has no numpy / struct calls
        self._ints_c = {
            tid: [int(v) for v in arr.reshape(-1)] for tid, arr in graph.consts.items() if arr.dtype.kind in "iu"
        }
        self._reshape = {
            op.outputs[0]: op.opts.ints(0) for op in self.ops if op.code == RESHAPE and op.opts is not None
        }
        self._shared: dict[int, torch.Tensor] = {}
        self._graphs: dict[tuple, tuple] = {}

    def _c(self, tid: int) -> torch.Tensor:
        return self.consts[str(self._dequant.get(tid, tid))]

    def _ints(self, tid: int) -> list[int]:
        return self._ints_c[tid]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run the graph on `x` `[B, C, H, W]` (the file's NHWC input transposed); outputs in file order.

        On CUDA the first calls of an input shape capture a CUDA graph (the graphs are ~150 small kernels, launch
        bound); later calls replay it and return copies. At most `MAX_GRAPHS` shapes are captured, others run eagerly.
        """
        if torch.compiler.is_exporting() or torch.compiler.is_compiling():  # export / compile trace the operators
            return self._eager(x)
        if x.is_cuda and not torch.cuda.is_current_stream_capturing() and not torch.is_grad_enabled():
            key = (tuple(x.shape), x.dtype)
            if key not in self._graphs and len(self._graphs) < MAX_GRAPHS:
                self._graphs[key] = self._capture(x)
            if key in self._graphs:
                graph, static_in, static_out = self._graphs[key]
                static_in.copy_(x)
                graph.replay()
                return tuple(o.clone() for o in static_out)
        return self._eager(x)

    def _capture(self, x: torch.Tensor) -> tuple[torch.cuda.CUDAGraph, torch.Tensor, tuple[torch.Tensor, ...]]:
        static_in = x.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):  # cuDNN heuristics / workspace allocation outside the capture
                self._eager(static_in)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self._eager(static_in)
        return graph, static_in, out

    def _eager(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        g = self.graph
        if x.dim() == 4 and x.is_cuda:  # NHWC throughout (the weights are channels-last views): no layout copies
            x = x.contiguous(memory_format=torch.channels_last)
        env: dict[int, torch.Tensor] = {g.inputs[0]: x}
        for op, drop in zip(self.ops, self._release, strict=True):
            env[op.outputs[0]] = self._run(op, env)
            for i in drop:  # each activation is freed after its last use
                env.pop(i, None)
        return tuple(env[o] for o in g.outputs)

    def _get(self, env: dict[int, torch.Tensor], tid: int) -> torch.Tensor:
        return env[tid] if tid in env else self._c(tid)

    def _run(self, op: Op, env: dict[int, torch.Tensor]) -> torch.Tensor:  # noqa: C901, PLR0911, PLR0912 - one op table
        c, o = op.code, op.opts
        ins = op.inputs
        if c in (CONV_2D, DEPTHWISE_CONV_2D):
            x = env[ins[0]]
            w = self._c(ins[1])  # CONV_2D: [O, kh, kw, I]; depthwise: [1, kh, kw, C * m]
            bias = self._c(ins[2]) if len(ins) > 2 and ins[2] >= 0 else None
            assert o is not None  # noqa: S101
            same = o.scalar(0, "b") == 0
            sw, sh = o.scalar(1, "i"), o.scalar(2, "i")
            if c == CONV_2D:
                act, dw, dh = o.scalar(3, "b"), o.scalar(4, "i", 1), o.scalar(5, "i", 1)
                w, groups = w.permute(0, 3, 1, 2), 1
            else:
                act, dw, dh = o.scalar(4, "b"), o.scalar(5, "i", 1), o.scalar(6, "i", 1)
                w, groups = w.permute(3, 0, 1, 2), w.shape[3]
            kh, kw = w.shape[2:]
            if same:
                py, px = _same_pad(x.shape[2], kh, sh, dh), _same_pad(x.shape[3], kw, sw, dw)
                if py == px and py[0] == py[1]:  # symmetric: let conv pad
                    x = F.conv2d(x, w, bias, (sh, sw), (py[0], px[0]), (dh, dw), groups)
                else:
                    x = F.conv2d(F.pad(x, (*px, *py)), w, bias, (sh, sw), 0, (dh, dw), groups)
            else:
                x = F.conv2d(x, w, bias, (sh, sw), 0, (dh, dw), groups)
            return _act(x, act)
        if c in (ADD, MUL):
            a, b = self._get(env, ins[0]), self._get(env, ins[1])
            if b.dim() == 1 and a.dim() == 4:
                b = b.view(1, -1, 1, 1)
            elif a.dim() == 1 and b.dim() == 4:
                a = a.view(1, -1, 1, 1)
            y = a + b if c == ADD else a * b
            return _act(y, o.scalar(0, "b") if o is not None else 0)
        if c == PRELU:
            alpha, x = self._c(ins[1]), env[ins[0]]
            if x.dim() == 4 and alpha.numel() == x.shape[1]:  # per channel: one kernel (the where form launched three)
                return F.prelu(x, alpha.reshape(-1))
            return torch.where(x >= 0, x, x * alpha.reshape(-1, 1, 1))
        if c == RELU:
            return F.relu(env[ins[0]])
        if c == LOGISTIC:
            return env[ins[0]].sigmoid()
        if c in (MAX_POOL_2D, AVERAGE_POOL_2D):
            assert o is not None  # noqa: S101
            x = env[ins[0]]
            same = o.scalar(0, "b") == 0
            sw, sh, fw, fh = (o.scalar(i, "i") for i in (1, 2, 3, 4))
            if same:
                py, px = _same_pad(x.shape[2], fh, sh), _same_pad(x.shape[3], fw, sw)
                x = F.pad(x, (*px, *py), value=float("-inf") if c == MAX_POOL_2D else 0.0)
            pool = F.max_pool2d if c == MAX_POOL_2D else F.avg_pool2d
            return _act(pool(x, (fh, fw), (sh, sw)), o.scalar(5, "b"))
        if c == PAD:
            x, p = env[ins[0]], self._ints(ins[1])  # [[n0,n1],[t,b],[l,r],[c0,c1]] in NHWC
            return F.pad(x, (p[4], p[5], p[2], p[3], p[6], p[7]))
        if c == RESHAPE:
            x = env[ins[0]]
            shape = self._ints_c[ins[1]] if len(ins) > 1 and ins[1] in self._ints_c else self._reshape[op.outputs[0]]
            if x.dim() == 4:
                x = x.permute(0, 2, 3, 1)
            y = x.reshape(x.shape[0], *shape[1:])
            return y.permute(0, 3, 1, 2) if y.dim() == 4 else y
        if c == CONCATENATION:
            assert o is not None  # noqa: S101
            xs = [self._get(env, i) for i in ins]
            return _act(torch.cat(xs, _nhwc_axis(o.scalar(0, "i"), xs[0].dim())), o.scalar(1, "b"))
        if c == RESIZE_BILINEAR:
            assert o is not None  # noqa: S101
            size = self._ints(ins[1])
            return F.interpolate(env[ins[0]], size=tuple(size), mode="bilinear", align_corners=bool(o.scalar(2, "b")))
        if c == MEAN:
            axes = [_nhwc_axis(a, 4) for a in self._ints(ins[1])]
            return env[ins[0]].mean(axes, keepdim=bool(o.scalar(0, "b")) if o is not None else False)
        if c == FULLY_CONNECTED:
            x = env[ins[0]]
            bias = self._c(ins[2]) if len(ins) > 2 and ins[2] >= 0 else None
            if x.dim() == 4:
                x = x.permute(0, 2, 3, 1)
            return _act(F.linear(x.reshape(x.shape[0], -1), self._c(ins[1]), bias), o.scalar(0, "b") if o else 0)
        msg = f"unsupported TFLite operator {c}"
        raise NotImplementedError(msg)
