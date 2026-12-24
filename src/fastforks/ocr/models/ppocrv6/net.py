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
import math
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._optimize import conv_ops
from fastforks.kernels import ocr_levels
from fastforks.shared.bn_fold import fold_conv_bn
from fastforks.shared.liveness import release_after

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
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
    if isinstance(v, int):
        return [v]
    if isinstance(v, torch.Tensor):
        return [int(i) for i in v.reshape(-1).tolist()]
    return [int(i) for i in v]


_Step = tuple[str, list[int], dict[str, Any], list[int]]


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


_FVM_ACTS = {"none": 0, "relu": conv_ops.RELU, "hardswish": conv_ops.HARDSWISH, "gelu": conv_ops.GELU}


@_op("fvm_pointwise")
def _fvm_pointwise(x, w, bias, residual=None, *, act):
    """`pointwise_act` as one fvm_conv kernel, bias and activation (or residual add) in its epilogue.

    One-pixel maps (the squeeze-excitation convolutions) and broadcast residuals stay on `pointwise_act`.
    """
    shape = (x.shape[0], w.shape[0], *x.shape[2:])
    if not _nhwc(x) or (residual is not None and (residual.shape != shape or not _nhwc(residual))):
        if act == "hardswish":
            return F.hardswish(_pointwise_act(x, w, bias, act="none"))
        return _pointwise_act(x, w, bias, residual, act=act)
    if act == "residual":
        return conv_ops.conv_fused(x, w, bias.reshape(-1), residual, (0, 0), (1, 1), 0)
    return conv_ops.conv_fused(x, w, bias.reshape(-1), None, (0, 0), (1, 1), _FVM_ACTS[act])


@_op("se_gate")
def _se_gate(m, w1, b1, w2, b2, *, slope, offset):
    """A squeeze-excitation gate (`pointwise_act` relu, `pointwise_act`, `hardsigmoid`) in one `ocr_levels` launch."""
    return ocr_levels.se_gate(m, w1, b1, w2, b2, slope, offset)


@_op("se_scale")
def _se_scale(x, s, r=None):
    """A squeeze-excitation gate's multiply (and a residual add), vectorized on channels-last maps (`ocr_levels`)."""
    return ocr_levels.se_scale(x, s, r)


@_op("add_up")
def _add_up(x, r, *, shift):
    """`x + r` with `r` nearest-upsampled by `2**shift`, one channels-last pass (`ocr_levels`)."""
    return ocr_levels.se_scale(x, None, r, shift)


@_op("cat_nhwc")
def _cat_nhwc(*xs, shifts, extra=0):
    """A channel concat into a channels-last map, nearest power-of-two upsampling folded in (`ocr_levels`).

    `extra` channels are left free at the end for an `fvm_conv_into`.
    """
    return ocr_levels.cat_nhwc(list(xs), shifts, extra)


@_op("fvm_lin")
def _fvm_lin(x, w, bias=None, *, act):
    """`x @ w^T + bias` as one fused GEMM, the activation (code) in its epilogue."""
    return conv_ops.lin(x, w, bias, act=act)


@_op("fvm_conv")
def _fvm_conv(x, w, bias=None, *, strides, padding, act):
    """A k x k convolution (one group) on fvm_conv, channels-last, the activation (code) in its epilogue."""
    return conv_ops.conv_fused(x, w, None if bias is None else bias.reshape(-1), None, padding, strides, act)


@_op("fvm_conv_into")
def _fvm_conv_into(x, buf, w, bias=None, *, strides, padding, act):
    """`fvm_conv` written into the last channels of a concat buffer `buf`; returns `buf`."""
    out = buf[:, buf.shape[1] - w.shape[0] :]
    conv_ops.conv_fused(x, w, None if bias is None else bias.reshape(-1), None, padding, strides, act, out=out)
    return buf


@_op("fvm_depthwise")
def _fvm_depthwise(x, w_rsc, bias=None, *, strides, padding, act):
    """A depthwise convolution (fp32 accumulation), weight `[R, S, C]`, channels-last."""
    return conv_ops.dwconv(x, w_rsc, None if bias is None else bias.reshape(-1), strides, padding, act)


def _explicit_pads(attrs: dict[str, Any], kernel: Sequence[int], *, single: bool) -> list[int] | None:
    """A convolution's symmetric padding for fvm_conv, or None.

    A stride-1 SAME padding (Paddle puts the odd extra row / column after: the 2x2 detector stem convs) becomes the
    larger symmetric padding; the caller gives the (single-use) weight a zero first row / column: the same products and
    no `F.pad` copy of the input.
    """
    if attrs["padding_algorithm"] == "EXPLICIT":
        return list(_pad(attrs["paddings"]))
    if attrs["padding_algorithm"] != "SAME" or list(attrs["strides"]) != [1, 1] or not single:
        return None
    return [r - 1 - (r - 1) // 2 for r in kernel]


@_op("conv_small")
def _conv_small(x, w, bias=None, *, strides, paddings, padding_algorithm, act, **_):
    """A convolution with few channels on `ocr_levels.conv_small` (no `F.pad` copy for SAME, relu / gelu epilogue)."""
    if padding_algorithm == "SAME":  # Paddle: the larger half of an odd total goes after
        out = [-(-n // st) for n, st in zip(x.shape[2:], strides, strict=True)]
        pad = [
            max((o - 1) * st + k - n, 0) // 2
            for o, st, k, n in zip(out, strides, w.shape[2:], x.shape[2:], strict=True)
        ]
    else:
        pad = list(_pad(paddings))
        out = [(n + 2 * p - k) // st + 1 for n, p, k, st in zip(x.shape[2:], pad, w.shape[2:], strides, strict=True)]
    b = None if bias is None else bias.reshape(-1)
    pads = cast("tuple[int, int]", tuple(pad))  # two spatial dims
    y = ocr_levels.conv_small(x, w, b, stride=tuple(strides), pad=pads, out=tuple(out), act=act)
    if y is not None:
        return y
    y = _conv(
        x, w, bias, strides=strides, paddings=paddings, dilations=[1, 1], groups=1, padding_algorithm=padding_algorithm
    )
    if act == 1:
        return F.relu(y)
    return F.gelu(y) if act else y


def _relu_epilogues(steps: list[_Step], uses: dict[int, int], output_id: int) -> list[_Step]:
    """Fold each relu / hardswish (conv_small: relu, exact gelu) into the convolution that is its input's sole user."""
    out: list[_Step] = []
    for name, ins, attrs, outs in steps:
        prev = out[-1] if out else None
        relu, hswish = name == "relu", name == "hardswish"
        act = 1 if relu else 4 if hswish else 5 if name == "gelu" and not attrs.get("approximate") else 0
        none = 0
        if prev is not None and prev[0] == "fvm_pointwise" and (relu or hswish):
            act, none = name, "none"
        fvm = {"fvm_conv", "fvm_depthwise", "fvm_pointwise"}
        if (
            act
            and prev is not None
            and prev[0] in ({*fvm, "conv_small"} if relu else fvm if hswish else {"conv_small"})
            and prev[2]["act"] == none
            and ins == prev[3]
            and uses[ins[0]] == 1
            and ins[0] != output_id
        ):
            out[-1] = (prev[0], prev[1], {**prev[2], "act": act}, outs)
            continue
        out.append((name, ins, attrs, outs))
    return out


@_op("fvm_convt")
def _fvm_convt(x, w, bias, *, kernel, act):
    """A conv transpose with kernel == stride (`Program._convt_epilogue`) on fvm_conv, channels-last.

    One 1x1 kernel `[NHW, C] x [C, kh kw K]` with the bias and activation in its epilogue, then a pixel-shuffle copy.
    """
    n, _, h, wd = x.shape
    kh, kw = kernel
    k = w.shape[0] // (kh * kw)
    y = conv_ops.conv_fused(x, w, bias, None, (0, 0), (1, 1), act).permute(0, 2, 3, 1)
    out = x.new_empty(n, h * kh, wd * kw, k)
    out.view(n, h, kh, wd, kw, k).copy_(y.view(n, h, wd, kh, kw, k).permute(0, 1, 3, 2, 4, 5))
    return out.permute(0, 3, 1, 2)


@_op("db_head")
def _db_head(x, w1, b1, w2, b2):
    """`fvm_convt` (relu), a 2x2 stride-2 conv transpose to one map, its bias and a sigmoid in one `ocr_levels` launch.

    PP-OCR's DB head tail; the 2x middle map (64 channels at 544x960 for PP-OCRv6-medium) is never stored.
    """
    y = ocr_levels.db_head(x, w1, b1, w2, b2)
    if y is None:
        mid = _fvm_convt(x, w1, b1, kernel=[2, 2], act=conv_ops.RELU)
        y = torch.sigmoid(_convt(mid, w2, strides=[2, 2], paddings=[0, 0], dilations=[1, 1], groups=1) + b2)
    return y


@_op("conv2d_transpose")
def _convt(x, w, *_, strides, paddings, dilations, groups, **__):
    kh, kw = w.shape[2:]
    few = w.shape[1] < 8  # noqa: PLR2004 - more filters: cuDNN's dgrad beats the matmul + copy
    if (
        _nhwc(x)
        and few
        and groups == 1
        and list(strides) == [kh, kw]
        and _pad(paddings) == (0, 0)
        and list(dilations) == [1, 1]
    ):
        # few filters, non-overlapping taps: one [NHW, C] x [C, kh kw K] matmul and a pixel shuffle (cuDNN's NHWC
        # dgrad took 2.3 ms for PP-OCRv6-medium's 64 -> 1 detector head at 1088x1920)
        n, c, h, wd = x.shape
        k = w.shape[1]
        y = x.permute(0, 2, 3, 1).reshape(-1, c) @ w.permute(0, 2, 3, 1).reshape(c, kh * kw * k)
        out = x.new_empty(n, h * kh, wd * kw, k)
        out.view(n, h, kh, wd, kw, k).copy_(y.view(n, h, wd, kh, kw, k).permute(0, 1, 3, 2, 4, 5))
        return out.permute(0, 3, 1, 2)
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


@_op("fvm_maxpool")
def _fvm_maxpool(x, kernel, *, strides, paddings, padding_algorithm, **attrs):
    """A stride-1 max pool on fvm_conv, channels-last fp16.

    An asymmetric SAME pad runs as the larger symmetric pad and a slice of the output (`pool2d`'s -inf `F.pad` copy
    and NHWC pool took 1.8 ms in PP-OCRv6-medium's detector stem).
    """
    k = _ints(kernel)
    if not (_nhwc(x) and x.dtype == torch.float16 and list(strides) == [1, 1] and not attrs["ceil_mode"]):
        return _pool(x, kernel, strides=strides, paddings=paddings, padding_algorithm=padding_algorithm, **attrs)
    if padding_algorithm == "SAME":
        before = [(ks - 1) // 2 for ks in k]
        pads = [ks - 1 - b for ks, b in zip(k, before, strict=True)]
    else:
        before = pads = list(_pad(paddings))
    h, w = x.shape[2:]
    y = conv_ops.maxpool(x, k, (1, 1), pads)
    (th, tw), (bh, bw) = pads, before
    return y[:, :, th - bh : th - bh + h + bh + th - k[0] + 1, tw - bw : tw - bw + w + bw + tw - k[1] + 1]


@_op("mean")
def _mean(x, axis, *, keepdim):
    return x.mean(_ints(axis), keepdim=keepdim)


@_op("nearest_interp")
def _nearest(x, *_, scale, out_h, out_w, **__):
    n, c, h, w = x.shape
    oh, ow = (out_h, out_w) if out_h > 0 else (int(h * scale[0]), int(w * scale[1]))
    sh, sw = oh // h, ow // w
    if _nhwc(x) and (oh, ow) == (sh * h, sw * w) and not (sh & (sh - 1) or sw & (sw - 1)):
        # power-of-two factors (exact source indices): one broadcast copy; PyTorch's NHWC nearest kernel took 1.9 ms of
        # PP-OCRv6-medium's detector at 1088x1920, ~3x its NCHW one
        y = x.permute(0, 2, 3, 1)[:, :, None, :, None].expand(n, h, sh, w, sw, c).reshape(n, oh, ow, c)
        return y.permute(0, 3, 1, 2)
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


_STATIC = {"full", "full_int_array", "reshape", "combine", "concat", "assign", "unsqueeze"}  # of constants: at load
_FOLD_INTO = {"conv2d", "depthwise_conv2d", "pointwise"}  # the convolutions `_fold_batch_norms` folds into
_PER_CHANNEL = {"batch_norm_", "hardswish"}  # commute with a squeeze of a spatial axis (`Program._sink_squeezes`)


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
            if all(i in known for i in ins) and name in _STATIC:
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
        """Run the 1x1 convolutions as batched matmuls: cuBLAS beats cuDNN's NCHW kernels on these maps.

        `fvm_convs` moves the float16 channels-last ones on to the fused conv.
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

    def channels_last(self) -> None:
        """Run the program channels-last (the 1x1 convolutions as plain `[NHW, C]` matmuls).

        Run after `pointwise_as_matmul`. The detector needs `fvm_convs` behind it: cuDNN's NHWC depthwise 9x9 is slow.
        """
        for name in self.bufs.values():
            t = getattr(self, name)
            if t.dim() == 4 and t.shape[2:] != (1, 1):  # noqa: PLR2004 - the convolution weights
                setattr(self, name, t.contiguous(memory_format=torch.channels_last))
        self.memory_format = torch.channels_last

    def fvm_convs(self) -> int:
        """Run the convolutions of a float16 CUDA channels-last program on fvm_conv; returns how many moved.

        Run after `channels_last` and `pointwise_epilogues`: biased 1x1 (`pointwise_act`) with the activation or
        residual in the kernel's epilogue, depthwise (fp32 accumulation) and k x k convolutions with channels and
        filters in multiples of 8.
        """
        self._merge_parallel_convs()
        self._sink_squeezes()
        self._fold_batch_norms()
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        steps, n, skip = [], 0, 0
        for at, (name, ins, attrs, outs) in enumerate(self.steps):
            if skip:
                skip -= 1
                continue
            fused = self._convt_epilogue(at, uses) or self._fvm_step(name, ins, attrs, outs, uses)
            pool = name == "pool2d" and attrs["pooling_type"] == "max" and not attrs["global_pooling"]
            if fused is None and pool and not attrs["adaptive"]:
                steps.append(("fvm_maxpool", ins, attrs, outs))
                continue
            steps.append(fused or (name, ins, attrs, outs))
            n, skip = n + (fused is not None), 2 * (fused is not None and fused[0] == "fvm_convt")
        self.steps = self._db_heads(_relu_epilogues(steps, uses, self.output_id), uses)
        return n

    def _db_heads(self, steps: list[_Step], uses: dict[int, int]) -> list[_Step]:
        """Fold PP-OCR's DB head tail into one `db_head`, each step the sole user of the one before.

        `fvm_convt` (relu), a 2x2 stride-2 conv transpose to one map, a scalar bias add, a sigmoid.
        """
        out: list[_Step] = []
        for step in steps:
            name, ins, _, outs = step
            if name == "sigmoid" and len(out) >= 3:  # noqa: PLR2004
                (a, a_ins, a_at, a_outs), (t, t_ins, t_at, t_outs), (d, d_ins, _, d_outs) = out[-3:]
                b = [i for i in d_ins if i != t_outs[0]]
                w2 = getattr(self, self.bufs[t_ins[1]]) if t == "conv2d_transpose" and t_ins[1] in self.bufs else None
                if (
                    a == "fvm_convt" and a_at == {"kernel": [2, 2], "act": 1} and w2 is not None
                    and w2.shape[1:] == (1, 2, 2) and list(t_at["strides"]) == [2, 2]
                    and _pad(t_at["paddings"]) == (0, 0) and t_at["groups"] == 1 and list(t_at["dilations"]) == [1, 1]
                    and t_ins[0] == a_outs[0] and d == "add" and len(b) == 1 and b[0] in self.bufs
                    and getattr(self, self.bufs[b[0]]).numel() == 1 and ins == d_outs
                    and uses[a_outs[0]] == uses[t_outs[0]] == uses[d_outs[0]] == 1
                ):  # fmt: skip
                    out[-3:] = [("db_head", [*a_ins, t_ins[1], b[0]], {}, outs)]
                    continue
            out.append(step)
        return out

    def _centred_conv(self, ins: list[int], attrs: dict[str, Any], uses: dict[int, int]) -> bool:
        """A stride-1 biased convolution with odd kernel sizes and centred zero padding, its weight used once."""
        w = getattr(self, self.bufs[ins[1]]) if ins[1] in self.bufs and len(ins) == 3 and ins[2] in self.bufs else None  # noqa: PLR2004
        return (
            w is not None
            and uses[ins[1]] == 1
            and attrs["groups"] == 1
            and list(attrs["strides"]) == list(attrs["dilations"]) == [1, 1]
            and attrs["padding_algorithm"] == "EXPLICIT"
            and list(attrs["paddings"]) == [(k - 1) // 2 for k in w.shape[2:]]
            and all(k % 2 for k in w.shape[2:])
        )

    def _merge_parallel_convs(self) -> None:
        """Sum centred convolutions of one input whose outputs are only added into one convolution.

        PP-OCRv6's detector neck (IntraCL blocks: k x k + k x 1 + 1 x k, then two adds) runs one k x k conv per group.
        """
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        group: dict[int, tuple[int, list[int]]] = {}  # output id -> (input id, its conv steps)
        drop: set[int] = set()
        for at, (name, ins, attrs, outs) in enumerate(self.steps):
            if name == "conv2d" and self._centred_conv(ins, attrs, uses):
                group[outs[0]] = (ins[0], [at])
            elif (
                name == "add"
                and len(set(ins)) == 2  # noqa: PLR2004
                and all(i in group and uses[i] == 1 and i != self.output_id for i in ins)
                and group[ins[0]][0] == group[ins[1]][0]
            ):
                a, b = group.pop(ins[0]), group.pop(ins[1])
                group[outs[0]] = (a[0], a[1] + b[1])
                drop.add(at)
        steps = list(self.steps)
        for out, (_, idx) in group.items():
            if len(idx) == 1:
                continue
            ws = [getattr(self, self.bufs[steps[i][1][1]]) for i in idx]
            size = [max(w.shape[d] for w in ws) for d in (2, 3)]
            merged = ws[0].new_zeros(*ws[0].shape[:2], *size, dtype=torch.float32)
            for w in ws:
                oh, ow = ((n - k) // 2 for n, k in zip(size, w.shape[2:], strict=True))
                merged[:, :, oh : oh + w.shape[2], ow : ow + w.shape[3]] += w.float()
            bias = sum(getattr(self, self.bufs[steps[i][1][2]]).float() for i in idx)
            name, ins, attrs, _ = steps[idx[0]]
            fmt = _CL if ws[0].is_contiguous(memory_format=_CL) else torch.contiguous_format
            setattr(self, self.bufs[ins[1]], merged.to(ws[0].dtype, memory_format=fmt))
            setattr(self, self.bufs[ins[2]], bias.to(ws[0].dtype))
            steps[idx[0]] = (name, ins, {**attrs, "paddings": [(k - 1) // 2 for k in size]}, [out])
            drop.update(idx[1:])
        self.steps = [s for at, s in enumerate(steps) if at not in drop]

    def _sink_squeezes(self) -> None:
        """Move each squeeze of a 4D map's spatial axis after the batch norms / hardswish that read it (sole user).

        The convolution before it then takes the batch norm as a bias and the hardswish in its epilogue: PP-OCRv6's
        recogniser neck (conv 1 x k, squeeze, batch norm, hardswish; twice) as two fvm_conv launches.
        """
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        steps: list[_Step] = []
        maps: set[int] = set()  # 4D maps: convolution outputs
        for name, ins, attrs, outs in self.steps:
            sq = steps[-1] if steps else None
            if (
                name in _PER_CHANNEL
                and sq is not None
                and sq[0] == "squeeze"
                and ins[0] == sq[3][0]
                and uses[ins[0]] == 1
                and sq[1][0] in maps
                and sq[1][1] in self.consts
                and all(a % 4 in {2, 3} for a in _ints(self.consts[sq[1][1]]))  # not N, C: per channel
            ):  # x -> squeeze -> s -> op -> o  becomes  x -> op -> s -> squeeze -> o
                steps[-1] = (name, [sq[1][0], *ins[1:]], attrs, [sq[3][0], *outs[1:]])
                steps.append((sq[0], [sq[3][0], sq[1][1]], sq[2], outs[:1]))
                maps.add(sq[3][0])
                continue
            if name in _FOLD_INTO or name == "pointwise_act":
                maps.add(outs[0])
            steps.append((name, ins, attrs, outs))
        self.steps = steps

    def _fold_batch_norms(self) -> None:
        """Fold each inference batch norm into the convolution before it (its sole user; weight used once) as a bias.

        PP-OCRv6-tiny's recogniser stem (conv 3 -> 24, batch norm, gelu) then runs as one `conv_small`, the detector
        neck's 1x1 conv, batch norm, relu as one `fvm_pointwise`.
        """
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        steps: list[_Step] = []
        for name, ins, attrs, outs in self.steps:
            prev = steps[-1] if steps else None
            if (
                name == "batch_norm_"
                and prev is not None
                and (prev[0] in _FOLD_INTO or (prev[0] == "pointwise_act" and prev[2]["act"] == "none"))
                and ins[0] == prev[3][0]
                and uses[ins[0]] == 1
                and uses[prev[1][1]] == 1
                and all(i in self.bufs for i in [*prev[1][1:], *ins[1:5]])
            ):
                w, *b = (getattr(self, self.bufs[i]) for i in prev[1][1:])
                mean, var, gamma, beta = (getattr(self, self.bufs[i]) for i in ins[1:5])
                fmt = _CL if w.is_contiguous(memory_format=_CL) else torch.contiguous_format
                w, shift = fold_conv_bn(
                    w, b[0].reshape(-1) if b else None, gamma, beta, mean, var, attrs["epsilon"],
                    order="centered", dtype_out=w.dtype,
                )  # fmt: skip
                w = w.contiguous(memory_format=fmt)
                setattr(self, self.bufs[prev[1][1]], w)
                nid = min(-2, *self.bufs) - 1
                self.register_buffer(f"bn{-nid}", shift.reshape(1, -1, 1, 1))
                self.bufs[nid] = f"bn{-nid}"
                if prev[0] == "pointwise":  # bias-less: the folded bias in the epilogue
                    prev = ("pointwise_act", prev[1], {"act": "none"}, prev[3])
                steps[-1] = (prev[0], [*prev[1][:2], nid], prev[2], outs[:1])
                continue
            steps.append((name, ins, attrs, outs))
        self.steps = steps

    def _fvm_step(
        self, name: str, ins: list[int], attrs: dict[str, Any], outs: list[int], uses: dict[int, int]
    ) -> _Step | None:
        """A convolution step on fvm_conv (rewriting its weight if needed), or None."""
        conv = name in _CONV_OPS or name == "pointwise_act"
        w = getattr(self, self.bufs[ins[1]]) if conv and ins[1] in self.bufs else None
        if w is None or w.dtype != torch.float16 or not w.is_cuda or self.memory_format != _CL:
            return None
        k, c = w.shape[:2]
        if name == "pointwise_act":
            ok = k % 8 == 0 and c % 8 == 0 and attrs["act"] in {*_FVM_ACTS, "residual"}
            return ("fvm_pointwise", ins, attrs, outs) if ok else None  # the same weight (1x1: contiguous is CL)
        pads = _explicit_pads(attrs, w.shape[2:], single=uses[ins[1]] == 1)
        depthwise = attrs["groups"] == k and c == 1 and uses[ins[1]] == 1
        if list(attrs["dilations"]) == [1, 1] and attrs["groups"] == 1 and (k % 8 or c % 8) and k % 4 == 0:
            small = {a: attrs[a] for a in ("strides", "paddings", "padding_algorithm")}
            ok = w.numel() <= 4096 and w.is_contiguous(memory_format=_CL)  # noqa: PLR2004 - conv_small's limit
            ok = ok and attrs["padding_algorithm"] in {"SAME", "EXPLICIT"}
            return ("conv_small", ins, {**small, "act": 0}, outs) if ok else None
        if (
            pads is None
            or list(attrs["dilations"]) != [1, 1]
            or k % 8
            or not ((attrs["groups"] == 1 and c % 8 == 0) or depthwise)
        ):
            return None
        grow = [p - (r - 1) // 2 for p, r in zip(pads, w.shape[2:], strict=True)]
        if attrs["padding_algorithm"] == "SAME" and grow != [0, 0]:  # a zero first row / column
            w = F.pad(w, (grow[1], 0, grow[0], 0)).contiguous(memory_format=_CL)
            setattr(self, self.bufs[ins[1]], w)
        if depthwise:
            setattr(self, self.bufs[ins[1]], conv_ops.rsc(w))
        new = {"strides": list(attrs["strides"]), "padding": pads, "act": 0}
        return ("fvm_depthwise" if depthwise else "fvm_conv", ins, new, outs)

    def logits_head(self) -> torch.Tensor | None:
        """End the recogniser at its classifier's matmul: drop the trailing bias `add` and class `softmax`.

        Returns the bias (None: no such tail, the program unchanged); `ocr_levels.softmax_best(out, bias)` gives the
        decoding's `ctc_best`. Each of the two passes over the `[B, T, classes]` maps took ~0.4 ms per PP-OCRv6-medium
        line batch.
        """
        (add, (x, b), _, (y,)), (soft, ins, attrs, outs) = self.steps[-2:]
        if not (add == "add" and soft == "softmax" and ins == [y] and outs == [self.output_id] and b in self.bufs):
            return None
        bias = getattr(self, self.bufs[b])
        if attrs["axis"] not in {-1, 2} or bias.dim() != 1:
            return None
        self.output_id = x
        self.steps = self.steps[:-2]
        name, ins, attrs, outs = self.steps[-1]
        if name == "matmul" and outs == [x] and ins[1] in self.bufs and not attrs["transpose_y"]:
            pad = -len(bias) % 8  # classes that never win: the fused GEMM (`fused_linears`) takes multiples of 8
            setattr(self, self.bufs[ins[1]], F.pad(getattr(self, self.bufs[ins[1]]), (0, pad)))
            bias = F.pad(bias, (0, pad), value=-math.inf)
        return bias

    def fused_linears(self) -> None:
        """Run each matmul with a float16 weight as one fused GEMM, with its bias add and SiLU in the epilogue."""
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        steps: list[_Step] = []
        for name, ins, attrs, outs in self.steps:
            w = getattr(self, self.bufs[ins[1]]) if name == "matmul" and ins[1] in self.bufs else None
            plain = w is not None and w.dtype == torch.float16 and w.dim() == 2 and uses[ins[1]] == 1  # noqa: PLR2004
            if plain and not (attrs["transpose_x"] or attrs["transpose_y"] or (w.shape[0] | w.shape[1]) % 8):
                setattr(self, self.bufs[ins[1]], w.t().contiguous())
                steps.append(("fvm_lin", ins, {"act": 0}, outs))
                continue
            prev = steps[-1] if steps else None
            if prev is not None and prev[0] == "fvm_lin" and prev[3][0] in ins and uses[prev[3][0]] == 1:
                bias = [i for i in ins if i in self.bufs and getattr(self, self.bufs[i]).dim() == 1]
                if name == "add" and bias and len(prev[1]) == 2 and not prev[2]["act"]:  # noqa: PLR2004
                    steps[-1] = ("fvm_lin", [*prev[1], bias[0]], {"act": 0}, outs)
                    continue
                if name == "swish" and not prev[2]["act"]:
                    steps[-1] = ("fvm_lin", prev[1], {"act": 3}, outs)
                    continue
            steps.append((name, ins, attrs, outs))
        self.steps = steps

    def se_gates(self) -> int:
        """Run each fp16 CUDA squeeze-excitation gate (1x1 relu, 1x1, hardsigmoid of a pooled map) as one `se_gate`.

        Its multiply becomes an `se_scale`.

        The pooled map's two GEMMs, two bias epilogues and hardsigmoid were ~8 launches per SE block (PP-OCRv6-tiny's
        detector: 13 blocks, launch-bound at 1080x1920); returns how many moved.
        """
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        steps: list[_Step] = []
        n = at = 0
        while at < len(self.steps):
            window = self.steps[at : at + 3]
            if len(window) == 3 and self._se_gate(window, uses):  # noqa: PLR2004 - fc relu, fc, hardsigmoid
                (_, fc1, _, _), (_, fc2, _, _), (_, _, attrs, outs) = window
                (m, w1, b1), (_, w2, b2) = fc1, fc2
                steps.append(("se_gate", [m, w1, b1, w2, b2], dict(attrs), outs))
                n, at = n + 1, at + 3
                continue
            steps.append(self.steps[at])
            at += 1
        gates = {outs[0] for name, _, _, outs in steps if name == "se_gate"}
        self.steps = [
            ("se_scale", sorted(ins, key=gates.__contains__), {}, outs)
            if name == "multiply" and len(ins) == 2 and len(gates.intersection(ins)) == 1  # noqa: PLR2004 - map, gate
            else (name, ins, attrs, outs)
            for name, ins, attrs, outs in steps
        ]
        return n

    def nhwc_concats(self) -> int:
        """Run each channel concat of a float16 channels-last program as one `cat_nhwc`; returns how many moved.

        Inputs made only for it by a power-of-two `nearest_interp` are read at the lower resolution instead, a 2 x 2
        SAME max pool (the PP-HGNetV2 stem: 0.37 ms in v6-medium) is taken on the fly. PyTorch's
        cat of channels-last maps is a strided generic copy (PP-OCRv6-small's detector stem 0.8 ms, its neck 0.35 ms
        plus 0.16 ms of upsampling).
        """
        if self.memory_format != _CL:
            return 0
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        made = {outs[0]: (name, ins, attrs) for name, ins, attrs, outs in self.steps}
        drop: set[int] = set()
        new: dict[int, _Step] = {}
        for name, ins, _, outs in self.steps:
            parts = made.get(ins[0], ("",))
            if name != "concat" or len(ins) != 2 or self.consts.get(ins[1]) not in (1, [1]) or parts[0] != "combine":  # noqa: PLR2004 - list, axis
                continue
            srcs, shifts, folded = [], [], [ins[0]]
            for i in parts[1]:
                shift = -1 if self._max_pool2(made.get(i), uses[i]) else self._nearest_shift(made.get(i), uses[i])
                srcs.append(made[i][1][0] if shift else i)
                shifts.append(shift)
                folded += [i] if shift else []
            if uses[ins[0]] == 1 and len(srcs) <= 4:  # noqa: PLR2004 - kernel arguments
                drop.update(folded)
                new[outs[0]] = ("cat_nhwc", srcs, {"shifts": shifts}, outs)
        self.steps = [new.get(s[3][0], s) for s in self.steps if s[3][0] not in drop]
        return len(new) + self._concat_convs_in_place()

    def _concat_convs_in_place(self) -> int:
        """Let each `cat_nhwc` whose last source is a once-used `fvm_conv` have that conv write into its buffer.

        The other sources are concatenated first, the conv's channels left free; returns how many moved. The
        PP-HGNetV2 stem's concat (2 x 2 pool + conv) copied the conv output again (v6-medium's detector: 0.7 ms).
        """
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        at = {outs[0]: k for k, (_, _, _, outs) in enumerate(self.steps)}
        ids = [i for _, ins, _, outs in self.steps for i in (*ins, *outs)]
        free = max([*ids, *self.bufs, *self.consts, self.input_id, self.output_id]) + 1
        steps: list[list[_Step]] = [[s] for s in self.steps]
        for k, (name, ins, attrs, outs) in enumerate(self.steps):
            j = at.get(ins[-1], -1) if name == "cat_nhwc" and len(ins) > 1 and attrs["shifts"][-1] == 0 else -1
            if j < 0 or self.steps[j][0] != "fvm_conv" or uses[ins[-1]] != 1 or any(at.get(i, -1) > j for i in ins):
                continue
            _, c_ins, c_attrs, _ = self.steps[j]
            w = getattr(self, self.bufs[c_ins[1]])
            if w.shape[1] == 8 and w.shape[0] <= 16:  # noqa: PLR2004 - fvm_conv's direct 8-channel stem kernel
                continue
            cat = ("cat_nhwc", ins[:-1], {"shifts": attrs["shifts"][:-1], "extra": w.shape[0]}, [free])
            steps[j] = [cat, ("fvm_conv_into", [c_ins[0], free, *c_ins[1:]], c_attrs, outs)]
            steps[k] = []
            free += 1
        moved = sum(not s for s in steps)
        if moved:
            self.steps = [s for group in steps for s in group]
        return moved

    def residual_adds(self) -> int:
        """Fold each 2-input `add` into its once-used `se_scale` or power-of-two `nearest_interp` input.

        Either becomes one channels-last pass (`se_scale` with a residual, `add_up`); returns how many moved. The adds
        and upsampling copies of PP-OCRv6-medium's FPN at 1088x1920 took ~1 ms.
        """
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        made = {outs[0]: (name, ins, attrs) for name, ins, attrs, outs in self.steps}
        drop: set[int] = set()
        new: dict[int, _Step] = {}
        for name, ins, _, outs in self.steps:
            if name != "add" or len(ins) != 2 or any(i in self.bufs or i in self.consts for i in ins):  # noqa: PLR2004
                continue
            for a, b in (ins, ins[::-1]):
                step = made.get(a, ("", [], {}))
                if step[0] == "se_scale" and len(step[1]) == 2 and uses[a] == 1:  # noqa: PLR2004 - map, gate
                    new[outs[0]] = ("se_scale", [*step[1], b], {}, outs)
                    drop.add(a)
                    break
                shift = self._nearest_shift(made.get(a), uses[a])
                if shift:
                    new[outs[0]] = ("add_up", [b, step[1][0]], {"shift": shift}, outs)
                    drop.add(a)
                    break
        self.steps = [new.get(s[3][0], s) for s in self.steps if s[3][0] not in drop]
        return len(new)

    def _max_pool2(self, step: tuple[str, list[int], dict[str, Any]] | None, uses: int) -> bool:
        """Whether a step is a once-used 2 x 2 stride-1 SAME `fvm_maxpool` (`cat_nhwc` shift -1)."""
        if step is None or step[0] != "fvm_maxpool" or uses != 1:
            return False
        a = step[2]
        same = a["padding_algorithm"] == "SAME" and not a["ceil_mode"]
        return same and self.consts.get(step[1][1]) == [2, 2] and list(a["strides"]) == [1, 1]

    @staticmethod
    def _nearest_shift(step: tuple[str, list[int], dict[str, Any]] | None, uses: int) -> int:
        """log2 of a `nearest_interp` step's integer power-of-two scale (used once), else 0."""
        if step is None or step[0] != "nearest_interp" or uses != 1:
            return 0
        a = step[2]
        s = a["scale"]
        if a["out_h"] > 0 or a["align_corners"] or len(s) != 2 or s[0] != s[1] or s[0] != int(s[0]):  # noqa: PLR2004 - h, w
            return 0
        k = int(s[0])
        return k.bit_length() - 1 if k > 1 and not k & (k - 1) else 0

    def _se_gate(self, window: list[_Step], uses: dict[int, int]) -> bool:
        (f1, i1, a1, o1), (f2, i2, a2, o2), (hs, i3, _, _) = window
        fc = {"pointwise_act", "fvm_pointwise"}
        if not (
            f1 in fc and f2 in fc and hs == "hardsigmoid" and a1["act"] == "relu" and a2["act"] == "none"
            and len(i1) == len(i2) == len(window) and i2[0] == o1[0] and i3 == o2 and uses[o1[0]] == uses[o2[0]] == 1
            and all(i in self.bufs for i in (*i1[1:], *i2[1:]))
        ):  # fmt: skip
            return False
        w1, b1, w2, b2 = (getattr(self, self.bufs[i]) for i in (*i1[1:], *i2[1:]))
        r, c = w1.shape[:2]
        return (
            all(t.dtype == torch.float16 and t.is_cuda and t.is_contiguous() for t in (w1, b1, w2, b2))
            and w1.shape == (r, c, 1, 1) and w2.shape == (c, r, 1, 1) and b1.numel() == r and b2.numel() == c
        )  # fmt: skip

    def _convt_epilogue(self, at: int, uses: dict[int, int]) -> _Step | None:
        """Step `at` as an `fvm_convt`, or None.

        If it is a non-overlapping fp16 conv transpose (kernel == stride) followed by its only consumers, a bias add and
        a relu; rewrites the weight to `[(i, j, k), C, 1, 1]` and the bias to `[(i, j, k)]`.
        """
        name, ins, attrs, outs = self.steps[at]
        if name != "conv2d_transpose" or at + 2 >= len(self.steps) or ins[1] not in self.bufs:
            return None
        (add, a_ins, _, a_outs), (relu, r_ins, _, r_outs) = self.steps[at + 1 : at + 3]
        w = getattr(self, self.bufs[ins[1]])
        c, k, kh, kw = w.shape
        b = [i for i in a_ins if i != outs[0]]
        if not (
            add == "add" and relu == "relu" and len(b) == 1 and b[0] in self.bufs and r_ins == a_outs
            and uses[outs[0]] == uses[a_outs[0]] == uses[ins[1]] == uses[b[0]] == 1
            and w.dtype == torch.float16 and w.is_cuda and c % 8 == 0 and k % 8 == 0
            and list(attrs["strides"]) == [kh, kw] and _pad(attrs["paddings"]) == (0, 0)
            and attrs["groups"] == 1 and list(attrs["dilations"]) == [1, 1]
            and getattr(self, self.bufs[b[0]]).numel() == k
        ):  # fmt: skip
            return None
        setattr(self, self.bufs[ins[1]], w.permute(2, 3, 1, 0).reshape(kh * kw * k, c, 1, 1).contiguous())
        setattr(self, self.bufs[b[0]], getattr(self, self.bufs[b[0]]).reshape(-1).repeat(kh * kw).contiguous())
        return ("fvm_convt", [ins[0], ins[1], b[0]], {"kernel": [kh, kw], "act": 1}, r_outs)

    memory_format = torch.contiguous_format

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the program on `x`."""
        out = self._run(x.contiguous(memory_format=self.memory_format))
        return out if self.memory_format == torch.contiguous_format else out.contiguous()

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        env: dict[int, Any] = {self.input_id: x}
        buffers, bufs, consts = self._buffers, self.bufs, self.consts  # the dict, not nn.Module.__getattr__ per input
        for (name, ins, attrs, outs), drop in zip(self.steps, self._release, strict=True):
            args = [env[i] if i in env else buffers[bufs[i]] if i in bufs else consts[i] for i in ins]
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
