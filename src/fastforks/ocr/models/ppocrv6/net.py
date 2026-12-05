# ruff: noqa: ANN001, ANN002, ANN003, ANN202, ANN401, PLR0913 - operator handlers take the op's own mixed arguments
"""A Paddle inference program (`inference.json`, PIR) as a PyTorch module.

PP-OCRv6's export is fully re-parameterised (RepDWConv, dilated re-parameterised kernels and the batch norms of the
convolutions are folded into plain convolutions), so the six networks are a few dozen convolution, activation,
reshape and attention operators in a straight line. `Program` reads that line once, keeps the parameters as torch
tensors and replays it with torch operators; every operator the six programs use is covered and any other raises.
Shape computations (`shape64`, `slice`, `stack`, ...) are small integer tensors kept on the CPU.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._optimize import conv_ops
from fastforks.kernels import ocr_levels
from fastforks.shared.liveness import release_after

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    import numpy as np

__all__ = ["Program"]

_OPS: dict[str, Callable[..., Any]] = {}


def _op(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        _OPS[name] = fn
        return fn

    return deco


def _attr(a: dict[str, Any]) -> Any:
    d = a["D"]
    if isinstance(d, list):
        return [x["D"] if isinstance(x, dict) else x for x in d]
    return d


def _ints(v: Any) -> list[int]:
    if isinstance(v, torch.Tensor):
        return [int(i) for i in v.reshape(-1).tolist()]
    return [int(i) for i in v]


def _pad(padding: list[int]) -> tuple[int, int]:
    return (padding[0], padding[1]) if len(padding) == 2 else (padding[0], padding[2])  # noqa: PLR2004


@_op("conv2d")
def _conv(x, w, bias=None, *, strides, paddings, dilations, groups, padding_algorithm, **_):
    pad = _pad(paddings)
    if padding_algorithm == "SAME":  # Paddle: the larger half of an odd total goes after
        pads = []
        for n, k, st, d in zip(x.shape[:1:-1], w.shape[:1:-1], strides[::-1], dilations[::-1], strict=True):
            total = max((-(-n // st) - 1) * st + (k - 1) * d + 1 - n, 0)
            pads += [total // 2, total - total // 2]
        x, pad = F.pad(x, pads), (0, 0)
    elif padding_algorithm != "EXPLICIT":
        msg = f"conv padding {padding_algorithm}"
        raise NotImplementedError(msg)
    return F.conv2d(x, w, None if bias is None else bias.flatten(), tuple(strides), pad, tuple(dilations), groups)


_OPS["depthwise_conv2d"] = _conv
_CONV_OPS = ("conv2d", "depthwise_conv2d")
_CL = torch.channels_last


def _nhwc(x: torch.Tensor) -> bool:
    """Whether `x` is a channels-last (not also plain contiguous) 4D map."""
    return x.dim() == 4 and not x.is_contiguous() and x.is_contiguous(memory_format=torch.channels_last)  # noqa: PLR2004


@_op("pointwise")
def _pointwise(x, w, bias=None, **_):
    """A 1x1 convolution (stride 1, no padding, one group) as one batched matmul over the NCHW map.

    On a channels-last map: one `[N * H * W, C] @ W^T + bias` (cuBLAS bias epilogue), channels-last out.
    """
    b, c, h, wd = x.shape
    if _nhwc(x):
        bias = None if bias is None else bias.reshape(-1)
        y = F.linear(x.permute(0, 2, 3, 1).reshape(-1, c), w.view(w.shape[0], c), bias)
        return y.view(b, h, wd, -1).permute(0, 3, 1, 2)
    y = torch.matmul(w.view(w.shape[0], c), x.reshape(b, c, h * wd))
    if bias is not None:
        y += bias.reshape(1, -1, 1)
    return y.view(b, -1, h, wd)


@_op("pointwise_act")
def _pointwise_act(x, w, bias, residual=None, *, act):
    """`_pointwise` with the bias and the following activation (or residual add) in one `ocr_levels` epilogue.

    On a channels-last map the bias rides cuBLAS' epilogue and the activation runs in place.
    """
    if _nhwc(x):
        y = _pointwise(x, w, bias)
        if act == "relu":
            return y.relu_()
        if act == "gelu":
            return F.gelu(y)
        if act == "residual" and residual is not None:
            return y.add_(residual) if residual.shape == y.shape else y + residual
        return y
    b, c, h, wd = x.shape
    y = torch.matmul(w.view(w.shape[0], c), x.reshape(b, c, h * wd))
    if residual is not None and not (residual.is_contiguous() and residual.shape == (b, y.shape[1], h, wd)):
        return (y.view(b, -1, h, wd) + bias.reshape(1, -1, 1, 1)) + residual
    return ocr_levels.bias_act(y, bias, act, residual).view(b, -1, h, wd)


_FVM_ACTS = {"none": 0, "relu": 1, "gelu": 5}  # fixed: fvm_conv's epilogue codes


@_op("fvm_pointwise")
def _fvm_pointwise(x, w, bias, residual=None, *, act):
    """`pointwise_act` as one fvm_conv kernel, bias and activation (or residual add) in its epilogue.

    One-pixel maps (the squeeze-excitation convolutions) and broadcast residuals stay on `pointwise_act`.
    """
    shape = (x.shape[0], w.shape[0], *x.shape[2:])
    if not _nhwc(x) or (residual is not None and (residual.shape != shape or not _nhwc(residual))):
        return _pointwise_act(x, w, bias, residual, act=act)
    if act == "residual":
        return conv_ops.conv_fused(x, w, bias.reshape(-1), residual, (0, 0), (1, 1), 0)
    return conv_ops.conv_fused(x, w, bias.reshape(-1), None, (0, 0), (1, 1), _FVM_ACTS[act])


@_op("fvm_conv")
def _fvm_conv(x, w, bias=None, *, strides, padding):
    """A k x k convolution (one group) on fvm_conv, channels-last."""
    return conv_ops.conv_fused(x, w, None if bias is None else bias.reshape(-1), None, padding, strides, 0)


@_op("fvm_depthwise")
def _fvm_depthwise(x, w_rsc, bias=None, *, strides, padding):
    """A depthwise convolution on fvm_conv (fp32 accumulation), weight `[R, S, C]`, channels-last."""
    return conv_ops.dwconv(x, w_rsc, None if bias is None else bias.reshape(-1), strides, padding, 0)


@_op("depthwise9")
def _depthwise9(x, w, bias=None, **_):
    """A depthwise 9x9 convolution (stride 1, padding 4) on the `ocr_levels` CUDA kernel."""
    return ocr_levels.depthwise9(x, w, bias)


@_op("conv2d_transpose")
def _convt(x, w, *_, strides, paddings, dilations, groups, **__):
    return F.conv_transpose2d(x, w, None, tuple(strides), _pad(paddings), 0, groups, tuple(dilations))


@_op("batch_norm_")
def _bn(x, mean, var, weight, bias, *, epsilon, **_):
    return F.batch_norm(x, mean, var, weight, bias, training=False, momentum=0.0, eps=epsilon)


@_op("pool2d")
def _pool(x, kernel, *, strides, paddings, pooling_type, padding_algorithm, global_pooling, adaptive, ceil_mode, **_):
    k, s = _ints(kernel), tuple(strides)
    if adaptive and pooling_type == "avg":  # the kernel input is the output size
        return F.adaptive_avg_pool2d(x, k)  # ty: ignore[invalid-argument-type]
    if global_pooling or adaptive or ceil_mode:
        msg = "pool2d variant"
        raise NotImplementedError(msg)
    if padding_algorithm == "SAME":
        pads = []
        for n, ks, st in zip(x.shape[:1:-1], k[::-1], s[::-1], strict=True):
            total = max((-(-n // st) - 1) * st + ks - n, 0)
            pads += [total // 2, total - total // 2]
        x = F.pad(x, pads, value=float("-inf") if pooling_type == "max" else 0.0)
        paddings = [0, 0]
    pad = _pad(paddings)
    if pooling_type == "max":
        return F.max_pool2d(x, k, s, pad)
    return F.avg_pool2d(x, k, s, pad, count_include_pad=False)


@_op("mean")
def _mean(x, axis, *, keepdim):
    return x.mean(_ints(axis), keepdim=keepdim)


@_op("nearest_interp")
def _nearest(x, *_, scale, out_h, out_w, **__):
    if out_h > 0:
        return F.interpolate(x, size=(out_h, out_w), mode="nearest")
    return F.interpolate(x, scale_factor=tuple(scale), mode="nearest")


@_op("hardsigmoid")
def _hardsigmoid(x, *, slope, offset):
    return (x * slope + offset).clamp(0, 1)


@_op("gelu")
def _gelu(x, *, approximate):
    return F.gelu(x, approximate="tanh" if approximate else "none")


@_op("reshape")
def _reshape(x, shape):
    dims = _ints(shape)
    return x.reshape([x.shape[i] if d == 0 else d for i, d in enumerate(dims)])


@_op("layer_norm")
def _ln(x, weight, bias, *, epsilon, begin_norm_axis):
    return F.layer_norm(x, tuple(x.shape[begin_norm_axis:]), weight, bias, epsilon)


@_op("slice")
def _slice(x, starts, ends, *, axes, decrease_axis, **_):
    idx = [slice(None)] * x.ndim
    for a, s, e in zip(axes, _ints(starts), _ints(ends), strict=True):
        idx[a] = slice(s, e)
    out = x[tuple(idx)]
    for a in sorted(decrease_axis, reverse=True):
        out = out.squeeze(a)
    return out


@_op("full")
def _full(*, shape, value, dtype, **_):
    return torch.full(shape, value, dtype=getattr(torch, dtype))


@_op("full_int_array")
def _full_ints(*, value, **_):
    return list(value)


_OPS["add"] = torch.add
_OPS["multiply"] = torch.mul
_OPS["relu"] = F.relu
_OPS["sigmoid"] = torch.sigmoid
_OPS["swish"] = F.silu
_OPS["hardswish"] = F.hardswish
_OPS["matmul"] = lambda x, y, *, transpose_x, transpose_y: torch.matmul(
    x.transpose(-1, -2) if transpose_x else x, y.transpose(-1, -2) if transpose_y else y
)
_OPS["softmax"] = lambda x, *, axis: F.softmax(x, axis)
_OPS["scale"] = lambda x, s, *, bias, bias_after_scale: x * s + bias if bias_after_scale else (x + bias) * s
_OPS["transpose"] = lambda x, *, perm: x.permute(perm)
_OPS["flatten"] = lambda x, *, start_axis, stop_axis: x.flatten(start_axis, stop_axis)
_OPS["squeeze"] = lambda x, axes: x.reshape(
    [d for i, d in enumerate(x.shape) if i not in {a % x.ndim for a in _ints(axes)}]
)
_OPS["shape64"] = lambda x: torch.tensor(list(x.shape), dtype=torch.int64)
_OPS["combine"] = lambda *xs: list(xs)
_OPS["concat"] = lambda xs, axis=0: torch.cat(xs, _ints(axis)[0] if not isinstance(axis, int) else axis)
_OPS["stack"] = lambda xs, *, axis: torch.stack(
    [x if isinstance(x, torch.Tensor) else torch.tensor(x) for x in xs], axis
)
_OPS["dropout"] = lambda x, *_, **__: x  # is_test
_OPS["assign"] = lambda x: x


def _unsqueeze(x, axes):
    for a in sorted(_ints(axes)):
        x = x.unsqueeze(a)
    return x


_OPS["unsqueeze"] = _unsqueeze


class Program(nn.Module):
    """The operators of a Paddle PIR `inference.json` with the parameters of `inference.pdiparams`."""

    def __init__(self, program: Path, arrays: Mapping[str, np.ndarray]) -> None:
        """Read the operator list, fold the static operators and keep the parameters as buffers."""
        super().__init__()
        ops = json.loads(program.read_text(encoding="utf-8"))["program"]["regions"][0]["blocks"][0]["ops"]
        self.param_ids: dict[int, str] = {}
        self.input_id = self.output_id = -1
        self.steps = []
        for o in ops:
            kind = o["#"]
            if kind == "p":
                pid = o["O"]["%"]
                self.param_ids[pid] = f"p{pid}"
                self.register_buffer(f"p{pid}", torch.from_numpy(arrays[o["A"][3]].copy()))
                continue
            name = kind.split(".", 1)[1]
            attrs = {a["N"]: _attr(a["AT"]) for a in o.get("A", []) if isinstance(a, dict) and "N" in a}
            attrs.pop("struct_name", None)
            ins, outs = [i["%"] for i in o.get("I", [])], [x["%"] for x in o.get("O", [])]
            if name == "data":
                self.input_id = outs[0]
            elif name == "fetch":
                self.output_id = ins[0]
            else:
                if name not in _OPS:
                    msg = f"unsupported Paddle operator {name!r}"
                    raise NotImplementedError(msg)
                self.steps.append((name, ins, attrs, outs))
        self._static()

    def _static(self) -> None:
        """Evaluate every operator that depends on constants and parameters only (bias reshapes, shape constants).

        Floating tensors become buffers (they follow `.to(device, dtype)`); integer tensors and lists stay on the CPU.
        """
        known: dict[int, Any] = {pid: getattr(self, n) for pid, n in self.param_ids.items()}
        known[0] = None
        rest = []
        for step in self.steps:
            name, ins, attrs, outs = step
            if all(i in known for i in ins) and name in {"full", "full_int_array", "reshape", "combine", "concat"}:
                known[outs[0]] = _OPS[name](*[known[i] for i in ins], **_kw(name, attrs))
            else:
                rest.append(step)
        self.steps = rest
        self._fuse_bias(known)
        used = {i for _, ins, _, _ in self.steps for i in ins}
        self.consts: dict[int, Any] = {}
        self.bufs: dict[int, str] = {}
        for pid, name in self.param_ids.items():
            if pid in used:
                self.bufs[pid] = name
            else:
                delattr(self, name)
        for i, v in known.items():
            if i in self.param_ids or i not in used:
                continue
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                self.register_buffer(f"c{i}", v.contiguous())
                self.bufs[i] = f"c{i}"
            else:  # integer tensors (axes, sizes) as lists: `.tolist()` of a constant breaks torch.export
                self.consts[i] = v.tolist() if isinstance(v, torch.Tensor) else v

    def _fuse_bias(self, known: dict[int, Any]) -> None:
        """`conv -> add(reshape(bias))` as one convolution with a bias."""
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        out: list[tuple[str, list[int], dict[str, Any], list[int]]] = []
        for step in self.steps:
            name, ins, _, outs = step
            prev = out[-1] if out else None
            if (
                name == "add"
                and prev is not None
                and prev[0] in {"conv2d", "depthwise_conv2d"}
                and prev[3][0] in ins
                and uses[prev[3][0]] == 1
            ):
                other = ins[1] if ins[0] == prev[3][0] else ins[0]
                b = known.get(other)
                if isinstance(b, torch.Tensor) and b.ndim == 4 and b.shape[0] == b.shape[2] == b.shape[3] == 1:  # noqa: PLR2004
                    out[-1] = (prev[0], [*prev[1], other], prev[2], outs)
                    continue
            out.append(step)
        self.steps = out

    def pointwise_as_matmul(self) -> None:
        """Run the 1x1 convolutions as batched matmuls (CUDA: cuBLAS beats cuDNN's NCHW kernels on these maps).

        The recogniser's 1x1 convolutions on its wide six-row maps took about half of PP-OCRv6-medium's convolution time
        on cuDNN; as matmuls the pipeline at 1080x1920 runs 224 -> 191 ms on an RTX 5060 Ti.
        """
        steps = []
        for name, ins, attrs, outs in self.steps:
            w = getattr(self, self.bufs[ins[1]]) if name == "conv2d" and ins[1] in self.bufs else None
            if (
                w is not None
                and w.shape[2:] == (1, 1)
                and attrs["groups"] == 1
                and list(attrs["strides"]) == [1, 1]
                and attrs["padding_algorithm"] in {"EXPLICIT", "SAME", "VALID"}
                and not any(attrs["paddings"])
            ):
                name = "pointwise"  # noqa: PLW2901
            steps.append((name, ins, attrs, outs))
        self.steps = steps

    def pointwise_epilogues(self) -> None:
        """Fuse each biased fp16 CUDA `pointwise` with its single consumer relu / exact gelu / residual add.

        Run after `pointwise_as_matmul`. PyTorch's broadcast bias add after the matmul is not vectorised; with the
        activation as a second pass both took ~40 of PP-OCRv6-medium's 163 ms GPU time at 1080x1920 (RTX 5060 Ti).
        """
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        steps: list[tuple[str, list[int], dict[str, Any], list[int]]] = []
        for step in self.steps:
            name, ins, attrs, outs = step
            prev = steps[-1] if steps else None
            if prev is not None and prev[0] == "pointwise" and len(prev[1]) == 3 and prev[3][0] in ins:  # noqa: PLR2004
                w = getattr(self, self.bufs[prev[1][1]])
                ok = w.dtype == torch.float16 and w.is_cuda and uses[prev[3][0]] == 1 and prev[3][0] != self.output_id
                gelu = None if attrs.get("approximate") else "gelu"
                act = {"relu": "relu", "gelu": gelu, "add": "residual"}.get(name)
                other = [i for i in ins if i != prev[3][0]]
                if act == "residual" and (len(other) != 1 or other[0] in self.bufs or other[0] in self.consts):
                    act = None
                if ok and act is not None:
                    steps[-1] = ("pointwise_act", prev[1] + other, {"act": act}, outs)
                    continue
            steps.append(step)
        for i, (name, ins, _, outs) in enumerate(steps):  # the rest: the bias alone, vectorised
            w = getattr(self, self.bufs[ins[1]]) if name == "pointwise" and len(ins) == 3 else None  # noqa: PLR2004
            if w is not None and w.dtype == torch.float16 and w.is_cuda:
                steps[i] = ("pointwise_act", ins, {"act": "none"}, outs)
        self.steps = steps

    def depthwise9_kernel(self) -> None:
        """Run the depthwise 9x9 convolutions on `ocr_levels.depthwise9` (CUDA fp16; ~6x PyTorch's generic kernel).

        The detector's 9x9 layers took ~10 of PP-OCRv6-medium's 39 ms detector time at 1088x1920 on an RTX 5060 Ti.
        """
        steps = []
        for name, ins, attrs, outs in self.steps:
            w = getattr(self, self.bufs[ins[1]]) if name in _CONV_OPS and ins[1] in self.bufs else None
            if (
                w is not None
                and w.dtype == torch.float16
                and w.is_cuda
                and w.shape[1:] == (1, 9, 9)
                and attrs["groups"] == w.shape[0]
                and list(attrs["strides"]) == [1, 1]
                and list(attrs["dilations"]) == [1, 1]
                and attrs["padding_algorithm"] == "EXPLICIT"
                and _pad(attrs["paddings"]) == (4, 4)
            ):
                name = "depthwise9"  # noqa: PLW2901
            steps.append((name, ins, attrs, outs))
        self.steps = steps

    def channels_last(self) -> None:
        """Run the program channels-last (cuDNN NHWC convolutions, the 1x1 convolutions as plain `[NHW, C]` matmuls).

        Run after `pointwise_as_matmul`. PP-OCRv6-medium's recogniser batch (6 x 48 x 2674, fp16, RTX 5060 Ti) runs
        32.3 -> 22.2 ms; its detector at 1088x1920 runs slower (27.9 -> 77 ms: cuDNN's NHWC depthwise 9x9).
        """
        for name in self.bufs.values():
            t = getattr(self, name)
            if t.dim() == 4 and t.shape[2:] != (1, 1):  # noqa: PLR2004 - the convolution weights
                setattr(self, name, t.contiguous(memory_format=torch.channels_last))
        self.memory_format = torch.channels_last

    def fvm_convs(self) -> int:
        """Run the convolutions of a float16 CUDA channels-last program on fvm_conv; returns how many moved.

        Run after `channels_last` and `pointwise_epilogues`: biased 1x1 (`pointwise_act`) with the activation or
        residual in the kernel's epilogue, depthwise (fp32 accumulation; cuDNN's grouped direct kernel took 2.9 of
        PP-OCRv6-medium's 20 ms per recogniser batch on its stride-(2, 1) layers) and k x k convolutions with
        channels and filters in multiples of 8. PP-OCRv6-medium's recogniser at 1080x1920 runs 82.7 -> 57.8 ms on an
        RTX 5060 Ti (results/kgap_trt/ocr_v6).
        """
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        steps, n = [], 0
        for name, ins, attrs, outs in self.steps:
            conv = name in _CONV_OPS or name == "pointwise_act"
            w = getattr(self, self.bufs[ins[1]]) if conv and ins[1] in self.bufs else None
            if w is None or w.dtype != torch.float16 or not w.is_cuda or self.memory_format != _CL:
                steps.append((name, ins, attrs, outs))
                continue
            k, c = w.shape[:2]
            if name == "pointwise_act" and k % 8 == 0 and c % 8 == 0 and attrs["act"] in {*_FVM_ACTS, "residual"}:
                name = "fvm_pointwise"  # noqa: PLW2901 - the same weight (1x1: contiguous is channels-last)
                n += 1
            elif (
                name in _CONV_OPS
                and attrs["padding_algorithm"] == "EXPLICIT"
                and list(attrs["dilations"]) == [1, 1]
                and k % 8 == 0
                and ((attrs["groups"] == 1 and c % 8 == 0) or (attrs["groups"] == k and c == 1 and uses[ins[1]] == 1))
            ):
                if attrs["groups"] == k:
                    setattr(self, self.bufs[ins[1]], w[:, 0].permute(1, 2, 0).contiguous())
                name = "fvm_depthwise" if attrs["groups"] == k else "fvm_conv"  # noqa: PLW2901
                attrs = {"strides": list(attrs["strides"]), "padding": list(_pad(attrs["paddings"]))}  # noqa: PLW2901
                n += 1
            steps.append((name, ins, attrs, outs))
        self.steps = steps
        return n

    memory_format = torch.contiguous_format

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the program on `x`."""
        out = self._run(x.contiguous(memory_format=self.memory_format))
        return out if self.memory_format == torch.contiguous_format else out.contiguous()

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        env: dict[int, Any] = {self.input_id: x}
        for (name, ins, attrs, outs), drop in zip(self.steps, self._release, strict=True):
            args = [
                env[i] if i in env else getattr(self, self.bufs[i]) if i in self.bufs else self.consts[i] for i in ins
            ]
            env[outs[0]] = _OPS[name](*args, **attrs)
            for i in drop:  # each activation is freed after its last use: the peak, not the sum of all activations
                env.pop(i, None)
        return env[self.output_id]

    @property
    def steps(self) -> list[tuple[str, list[int], dict[str, Any], list[int]]]:
        """The operators `(name, inputs, attributes, outputs)`; assigning a new list recomputes the liveness."""
        return self._steps

    @steps.setter
    def steps(self, steps: list[tuple[str, list[int], dict[str, Any], list[int]]]) -> None:
        self._steps = steps
        self._release = release_after(((ins, outs) for _, ins, _, outs in steps), {self.output_id})


def _kw(name: str, attrs: dict[str, Any]) -> dict[str, Any]:
    if name == "full":
        return {k: attrs[k] for k in ("shape", "value", "dtype")}
    if name == "full_int_array":
        return {"value": attrs["value"]}
    return {k: v for k, v in attrs.items() if k == "axis"}
