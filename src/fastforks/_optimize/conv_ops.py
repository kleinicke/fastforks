# ruff: noqa: PLR0913, PLR0917 - the kernel argument lists
"""The `fastforks.kernels.fvm_conv` ops (fused conv, depthwise conv, pools, input packing, token GEMM `lin`).

Split from `ops` so that a kernels backend that only needs fvm_conv imports (and its card lists) only fvm_conv; `ops`
re-exports every name. Conventions as in `ops`: fp16 NCHW tensors in channels-last memory unless noted; `act` is 0 or
one of the codes below.
"""

from __future__ import annotations

import ctypes
import functools
import itertools
import math
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import compute_capability, current_stream, half_rate_fp32_acc, note_fallback, shared_memory
from fastforks._core.patch import override, reachable
from fastforks.kernels import fvm_conv
from fastforks.kernels._gemm import (
    ACC32,
    EXACT,
    _orin,
    bulk_rows,
    by_cublas,
    columns,
    need_act,
    pixel_stride,
    products,
    tile,
    torch_linear,
)
from fastforks.kernels.dw_conv import dwconv  # noqa: F401 - re-exported

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fastforks.kernels.fvm_conv import FvmLibrary

_CL = torch.channels_last
_HALF = torch.float16
_MAX_DEVICES = 64
# the epilogue's activation codes (0: none); LEAKY, LEAKY_001: LeakyReLU(0.2), LeakyReLU(0.01); SLOPE: one of slope
# `affine[0]` (0 to < 1; `conv_fused`, `epilogue` and `dwconv` only); MISH: not in `dwconv`; neither with `after`, in
# `conv_brick` or `Deconv`. What an op does not know raises a ValueError (`need_act`, `_need_rare`)
RELU, RELU6, SILU, HARDSWISH, GELU, GELU_TANH, LEAKY, LEAKY_001, SIGMOID, TANH, SLOPE, MISH = range(1, 13)

_LIBS: list[FvmLibrary | None] = [None] * _MAX_DEVICES


def _conv(t: torch.Tensor) -> FvmLibrary:
    d = t.get_device()
    lib = _LIBS[d]
    if lib is None:
        lib = _LIBS[d] = fvm_conv.load(t.device)
    return lib


def _check(rc: int, what: str) -> None:
    if rc:
        msg = f"{what} failed (rc {rc})"
        raise RuntimeError(msg)


def _check_fused(rc: int, what: str) -> None:
    if rc == 1:
        msg = f"{what}: a geometry the kernel does not take or a tensor that does not start at a multiple of 16 bytes"
        raise ValueError(msg)
    _check(rc, what)


def _need_rare(op: str, act: int, affine: tuple[float, float] | None = None, *, after: bool = False) -> None:
    """For an `act` that is none of 0 to TANH: raise unless it is SLOPE with its slope or MISH without `affine`."""
    need_act(op, act, MISH)
    slope, shift = affine or (1.0, 0.0)
    if after or shift or (0 <= slope < 1) != (act == SLOPE) or (act == MISH and slope != 1):
        msg = f"{op}: no activation {act} with affine {affine}, after {after}"
        raise ValueError(msg)


def _p(t: torch.Tensor | None) -> int:
    return 0 if t is None else t.data_ptr()


def rsc(w: torch.Tensor) -> torch.Tensor:
    """A depthwise weight `[C, 1, R, S]` as the `[R, S, C]` of `dwconv`."""
    return w.detach()[:, 0].permute(1, 2, 0).contiguous()


def _empty(n: int, c: int, h: int, w: int, like: torch.Tensor) -> torch.Tensor:
    return torch.empty((n, c, h, w), dtype=_HALF, device=like.device, memory_format=_CL)


def _osz(length: int, k: int, s: int, p: int, *, ceil: bool = False) -> int:
    """PyTorch pooling output size (ceil mode: the last window must start inside the input or the left padding)."""
    o = (length + 2 * p - k + s - 1) // s + 1 if ceil else (length + 2 * p - k) // s + 1
    if ceil and (o - 1) * s >= length + p:
        o -= 1
    return o


def _cl_slice(t: torch.Tensor) -> int:
    """Pixel stride of a channels-last fp16 4-D tensor that may be a channel slice of a wider buffer; 0 if not one."""
    if t.dim() != 4 or t.dtype != _HALF:  # noqa: PLR2004
        return 0
    l3 = pixel_stride(t)
    return l3 if l3 % 8 == 0 and t.data_ptr() % 16 == 0 else 0


def _out_ld(y: torch.Tensor, n: int, k: int, p: int, q: int, what: str) -> int:
    ldy = pixel_stride(y) if tuple(y.shape) == (n, k, p, q) else 0
    if not (ldy and ldy % 8 == 0 and y.data_ptr() % 16 == 0 and y.dtype == _HALF):
        msg = f"{what}: out must be a 16-byte aligned channels-last fp16 channel slice of shape {(n, k, p, q)}"
        raise ValueError(msg)
    return ldy


def _need_half(op: str, **ts: torch.Tensor | None) -> None:
    """Raise unless every given tensor is fp16: the kernels read raw fp16 pointers, another dtype would be garbage."""
    bad = [k for k, t in ts.items() if t is not None and t.dtype != _HALF]
    if bad:
        msg = f"{op}: {', '.join(bad)} must be float16"
        raise ValueError(msg)


def _need_conv(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, res: torch.Tensor | None) -> None:
    """Raise unless all are fp16 and the weight `[K, C, ...]` and bias `[K]` fit x: the kernel would read past them."""
    fits = x.dtype is w.dtype is _HALF and w.shape[1] == x.shape[1] and (res is None or res.dtype is _HALF)
    if fits and (bias is None or (bias.dtype is _HALF and bias.shape == w.shape[:1] and bias.is_contiguous())):
        return
    _need_half("conv_fused", x=x, weight=w, bias=bias, residual=res)
    shapes = [None if t is None else tuple(t.shape) for t in (x, w, bias)]
    msg = f"conv_fused: x, weight and bias do not fit each other: {shapes}"
    raise ValueError(msg)


def _affine(k: int, scale: torch.Tensor | None, shift: torch.Tensor | None) -> tuple[int, int]:
    """The pointers of a conv's fp32 `[K]` scale and shift."""
    if scale is shift is None:
        return 0, 0
    for t in (scale, shift):
        if t is not None and not (t.dtype == torch.float32 and t.shape == (k,) and t.is_contiguous()):
            msg = f"scale and shift must be contiguous float32 [{k}], got {tuple(t.shape)} {t.dtype}"
            raise ValueError(msg)
    return _p(scale), _p(shift)


def _conv_view(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Read an aligned channels-last slice in place, or pack it."""
    ld = _cl_slice(x)
    if ld > x.shape[1]:
        return x, ld
    return x.contiguous(memory_format=_CL), 0


def _volume(shape: tuple[int, ...], device: torch.device, out: torch.Tensor | None) -> torch.Tensor:
    """`out`, or a new map for the output of a 3-D conv."""
    cl = torch.channels_last_3d
    y = torch.empty(shape, dtype=_HALF, device=device, memory_format=cl) if out is None else out
    if y.shape != shape or y.dtype != _HALF or not y.is_contiguous(memory_format=cl):
        msg = f"conv_fused: out must be packed channels-last fp16 {shape}"
        raise ValueError(msg)
    return y


def _conv3d(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    res: torch.Tensor | None,
    padding: Sequence[int],
    stride: Sequence[int],
    act: int,
    scale: torch.Tensor | None,
    shift: torch.Tensor | None,
    affine: tuple[float, float] = (1.0, 0.0),
    *,
    after: bool = False,
    out: torch.Tensor | None = None,
    plain: bool = True,
) -> torch.Tensor:
    """`conv_fused` of volumes: x `[N, C, D, H, W]`, w `[K, C, T, R, S]`, packed."""
    late = act > TANH or affine != (1.0, 0.0)  # not in their kernels: a second pass
    if not plain or (late and after):
        msg = "conv_fused: volumes have no dilation, copy, extra, exact or times, and no affine with after"
        raise ValueError(msg)
    if late:
        y = _conv3d(x, w, bias, res, padding, stride, 0, scale, shift, out=out)
        return epilogue(y, act=act, affine=affine, out=y)
    _need_conv(x, w, bias, res)
    cl = torch.channels_last_3d
    x, w = x.contiguous(memory_format=cl), w.contiguous(memory_format=cl)
    n, c, *size = x.shape
    k, _, *taps = w.shape
    o, p, q = ((i + 2 * pad - t) // st + 1 for i, t, pad, st in zip(size, taps, padding, stride, strict=True))
    if min(o, p, q) < 1:
        msg = f"conv_fused: x {tuple(x.shape)} is smaller than the filter {tuple(w.shape)}"
        raise ValueError(msg)
    if fits_brick(w.shape, padding, stride, x.device):
        edge = 1 - padding[0]
        at = edge, x.shape[2] - edge
        v = [Voxels(x)]
        return conv_brick(v, w, bias, res, act, scale=scale, shift=shift, after=after, out=out, planes=at)[0]
    y = _volume((n, k, o, p, q), x.device, out)
    if res is not None:
        if res.shape != y.shape:
            msg = f"conv_fused: residual {tuple(res.shape)} vs output {tuple(y.shape)}"
            raise ValueError(msg)
        res = res.contiguous(memory_format=cl)
    cfg = tile(n * o * p * q, k, c, x.get_device(), taps=math.prod(taps))
    for flag, g, sums, weight in fvm_conv.launches3d(x, w, bias, (o, p, q), stride, padding):
        ptrs = sums.data_ptr(), _p(weight), g, _p(bias), *_affine(k, scale, shift), _p(res), y.data_ptr()
        rc = _conv(x).conv3d(cfg | flag, *ptrs, act, after, current_stream())
        _check(rc, f"fvm_conv conv3d cfg {cfg | flag} {(*x.shape,)} * {(*w.shape,)}")
    return y


def _per_channel(t: torch.Tensor, shape: tuple[int, ...]) -> bool:
    return t.dim() == len(shape) and t.numel() == t.shape[1] == shape[1]


def _times(t: torch.Tensor, shape: tuple[int, ...], cl: torch.memory_format, step: int) -> tuple[torch.Tensor, int]:
    """The factors of a map of this shape as the kernels read them, and their pixel stride (0: one per channel).

    `step`: the halfs the kernel loads at once.
    """
    if t.dtype is _HALF and t.shape == shape:
        ld = shape[1] if t.is_contiguous(memory_format=cl) else pixel_stride(t) if cl is _CL else 0
        fits = ld and not (ld % step or t.data_ptr() % (2 * step))
        return (t, ld) if fits else (t.clone(memory_format=cl), shape[1])
    if t.dtype is _HALF and _per_channel(t, shape):
        return t.reshape(-1).contiguous(), 0
    msg = f"times must be fp16 {shape} or [1, {shape[1]}, 1, ...], got {tuple(t.shape)} {t.dtype}"
    raise ValueError(msg)


def _rare(
    copy: torch.Tensor | None,
    extra: tuple[int, torch.Tensor] | None,
    times: torch.Tensor | None,
    shape: tuple[int, int, int, int],
    ldy: int,
    *,
    plain: bool,
) -> tuple[int, torch.Tensor | None, int, torch.Tensor | None]:
    """The map's channel for `conv_fused`, the factors as the kernel reads them, their pixel stride, late factors.

    `plain`: no `affine` nor SLOPE nor MISH, which the kernel takes instead of factors.
    """
    if copy is not None and _out_ld(copy, *shape, "conv_fused") != ldy:
        msg = "conv_fused: out and its copy need the same row stride"
        raise ValueError(msg)
    at, value = extra or (0, None)
    n, k, p, q = shape
    if value is not None and not (
        value.dtype == torch.float32 and value.is_contiguous() and value.numel() == n * p * q and 0 <= at < k
    ):
        msg = f"conv_fused: extra needs a channel < {k} and a contiguous float32 map of {n * p * q} pixels"
        raise ValueError(msg)
    pitch, late = 0, None
    fits = plain and copy is value is None and times is not None
    if times is not None and not (fits and (times.shape == shape or _per_channel(times, shape))):
        times, late = None, times
    elif times is not None:
        times, pitch = _times(times, shape, _CL, 8)
    return at, times, pitch, late


@functools.lru_cache(maxsize=4096)
def _geometry(
    x: tuple[int, ...], w: tuple[int, ...], device: int, ph: int, pw: int, sh: int, sw: int, dh: int, dw: int
) -> tuple[tuple[int, int, int, int], int, tuple[int, ...]]:
    """The output's shape for a map and a weight of these shapes, the tile, the geometry as `fvm_conv.FUSED` has it."""
    (n, c, h, wd), (k, _, r, s) = x, w
    p, q = (h + 2 * ph - dh * (r - 1) - 1) // sh + 1, (wd + 2 * pw - dw * (s - 1) - 1) // sw + 1
    if min(p, q) < 1:
        msg = f"conv_fused: x {tuple(x)} is smaller than the filter {tuple(w)}"
        raise ValueError(msg)
    return (n, k, p, q), tile(n * p * q, k, c, device, taps=r * s), (n, h, wd, c, k, r, s, ph, pw, sh, sw, dh, dw)


def conv_fused(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    res: torch.Tensor | None,
    padding: Sequence[int],
    stride: Sequence[int],
    act: int,
    dilation: Sequence[int] = (1, 1),
    *,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    after: bool = False,
    exact: bool = False,
    out: torch.Tensor | None = None,
    copy: torch.Tensor | None = None,
    extra: tuple[int, torch.Tensor] | None = None,
    minus_x: bool = False,
    affine: tuple[float, float] = (1.0, 0.0),
    times: torch.Tensor | None = None,
) -> torch.Tensor:
    """(act((conv(x, w) + bias) * scale + shift (+ res)) * affine[0] + affine[1]) (* times); w `[K, C, R, S]`.

    `scale`, `shift`: float32 `[K]`. `after`: relu(act(...) + res). `exact`: with `_gemm.EXACT` sums. `out`: written and
    returned, a channel slice of a channels-last buffer; `copy`: a second one, of the same row stride. `extra` (i, map):
    output channel i is that float32 map (one value per pixel) instead, `minus_x`: less the pixel's column. `times`: a
    map like the output or `[1, K, 1, 1]`; any other that broadcasts takes a second pass, as with `affine`, `copy`,
    `extra`, SLOPE or MISH. Volumes too, x `[N, C, D, H, W]` and w `[K, C, T, R, S]`, with `scale`, `shift`,
    `after`, `out` and, in a second pass and without `after`, `affine`, SLOPE and MISH. All channels-last.
    """
    if not 0 <= act <= TANH:
        _need_rare("conv_fused", act, affine, after=after)
    if x.dim() == 5:  # noqa: PLR2004
        plain = all(d == 1 for d in dilation) and not exact and copy is extra is times is None
        return _conv3d(x, w, bias, res, padding, stride, act, scale, shift, affine, after=after, out=out, plain=plain)
    # Packed inputs already have the kernel's default pixel stride. Only inspect
    # individual strides and alignment when a channel slice is possible.
    ldx = 0
    if not x.is_contiguous(memory_format=_CL):
        x, ldx = _conv_view(x)
    if not w.is_contiguous(memory_format=_CL):
        msg = "conv_fused: weight must be channels-last"
        raise ValueError(msg)
    _need_conv(x, w, bias, res)
    shape, cfg, geometry = _geometry(x.shape, w.shape, x.get_device(), *padding, *stride, *dilation)
    k = shape[1]
    if res is not None:
        if res.shape != shape and out is copy is extra is None and not (after or minus_x):
            y = conv_fused(x, w, bias, None, padding, stride, 0, dilation, scale=scale, shift=shift, exact=exact)
            y = apart(y, res, act, affine)
            return y if times is None else y * times
        res = (res if res.shape == shape else res.expand(shape)).contiguous(memory_format=_CL)
    cfg |= EXACT * exact
    y, ldy = (_empty(*shape, x), k) if out is None else (out, _out_ld(out, *shape, "conv_fused"))
    more, at, pitch, late = (0, 0, 0), 0, 0, None
    if not (copy is extra is times is None):
        plain = act < SLOPE and affine == (1.0, 0.0)
        at, times, pitch, late = _rare(copy, extra, times, shape, ldy, plain=plain)
        more = _p(copy), _p(extra[1] if extra else None), _p(times)
    ptrs = _p(bias), *_affine(k, scale, shift), _p(res), y.data_ptr(), *more
    rest = act, after, ldx, ldy, at, shape[3] if minus_x else 1, pitch, *affine
    pixels = shape[0] * shape[2] * shape[3]
    for flag, c, sums, weight in fvm_conv.launches(x, w, bias, pixels, stride, padding, dilation, exact=exact):
        g = *geometry[:3], c, *geometry[4:]
        args = fvm_conv.FUSED.pack(sums.data_ptr(), _p(weight), *ptrs, cfg | flag, *g, *rest)
        if rc := _conv(x).conv_fused(args, current_stream()):
            _check_fused(rc, f"fvm_conv conv_fused cfg {cfg | flag} x {tuple(x.shape)} w {tuple(w.shape)}")
    return y if late is None else torch.mul(y, late, out=out)


class Voxels(NamedTuple):
    """An input of `conv_brick`: fp16 `[N, C, D, H, W]`, channels-last.

    Attributes:
        x: The map, or `[N, d, h, w, cell, C]`: the voxels of an upsampling by `up`, still together per source voxel.
        scale: `[N, C, 2]`: scale and shift of a norm that has not been applied to `x` yet, or `None`.
        slope: Slope (<= 1) of the leaky ReLU after that norm.
        up: Voxels per cell and axis (1 or 2): `D = d * up[0]`, ...
        first: The plane of the volume `x` starts with (only planes that are read have to be there).
    """

    x: torch.Tensor
    scale: torch.Tensor | None = None
    slope: float = 1.0
    up: Sequence[int] = (1, 1, 1)
    first: int = 0


def fits_brick(
    shape: Sequence[int], padding: Sequence[int], stride: Sequence[int], device: torch.device | None = None
) -> bool:
    """Whether `conv_brick` is faster for a weight `[K, C, 3, 3, 3]`: few channels (64 -> 64 is 0.9x cuDNN)."""
    if torch.version.hip:  # it depends on the volume: `fvm_conv.fits_winograd`
        return False
    k, c, *taps = shape
    most = 64 if device is None or shared_memory(device) > 64 << 10 else 48  # channels that fit into a block's memory
    return (
        taps == [3, 3, 3]
        and tuple(padding) in {(1, 1, 1), (0, 1, 1)}
        and max(stride) == 1
        and k % 8 == c % 8 == 0
        and (c <= 32 or (c <= most and k <= 32))  # noqa: PLR2004 - measured (RTX 5060 Ti)
    )


def conv_brick(
    sources: Sequence[Voxels],
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    res: torch.Tensor | None = None,
    act: int = 0,
    *,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    after: bool = False,
    out: torch.Tensor | None = None,
    planes: tuple[int, int] | None = None,
    moments: bool = False,
    exact: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """`conv_fused` with `w` `[K, C, 3, 3, 3]` and `padding=1`, and the moments of its output (for `brick_scale`).

    `sources`: one or two, concatenated along the channels; the last one is a map. `planes`: only these of the output.
    `exact`: fp32 sums also on the cards that run them at half rate.
    """
    need_act("conv_brick", act, TANH)
    n, _, d, h, wd = sources[-1].x.shape
    k, c = w.shape[:2]
    first, stop = planes or (0, d)
    w = w.contiguous(memory_format=torch.channels_last_3d)
    y = _volume((n, k, stop - first, h, wd), w.device, out)
    v = fvm_conv.Volume()
    for i, (x, norm, slope, up, start) in enumerate(sources):
        cells = x.dim() == 6  # noqa: PLR2004 - [N, d, h, w, cell, C]
        v.C[i], v.D[i] = (x.shape[5], x.shape[1] * up[0]) if cells else (x.shape[1], x.shape[2])
        packed = x.is_contiguous() if cells else x.is_contiguous(memory_format=torch.channels_last_3d)
        if not packed or x.data_ptr() % 16 or x.numel() != n * v.D[i] * h * wd * v.C[i]:
            msg = f"conv_brick: source {i} {tuple(x.shape)} is not a packed volume with planes of {(h, wd)} voxels"
            raise ValueError(msg)
        v.x[i], v.scale[i], v.slope[i] = x.data_ptr() - start * h * wd * v.C[i] * 2, _p(norm), slope
    v.up[:] = [u.bit_length() - 1 for u in sources[0].up]
    _need_half("conv_brick", weight=w, bias=bias, residual=res, **{f"x{i}": s.x for i, s in enumerate(sources)})
    if sum(v.C) != c or (res is not None and res.shape != y.shape):
        msg = (
            f"conv_brick: {list(v.C)} channels * {tuple(w.shape)}, residual {None if res is None else tuple(res.shape)}"
        )
        raise ValueError(msg)
    if res is not None:
        res = res.contiguous(memory_format=torch.channels_last_3d)
    terms = _p(bias), *_affine(k, scale, shift), _p(res)
    p = fvm_conv.BrickConv(v, _p(w), *terms, _p(y), None, n, d, h, wd, c, k, stop - first, first, act, after)
    if torch.version.hip:
        return y, fvm_conv.volume_conv(p, w, moments=moments)
    lib, sums = _conv(w), None
    if moments:
        sums = torch.empty((n, lib.brick_runs(ctypes.addressof(p)), k, 4), device=w.device)
        p.moments = sums.data_ptr()
    rc = lib.brick_conv(ctypes.addressof(p), int(exact or not half_rate_fp32_acc(w.device)), current_stream())
    _check(rc, f"fvm_conv brick_conv {(n, c, d, h, wd)} * {tuple(w.shape)}")
    return y, sums


def brick_scale(moments: Sequence[torch.Tensor], w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    """`[N, K, 2]`: scale and shift of `InstanceNorm3d` with weight and bias `w`, `b` for a map with these moments.

    `moments`: of the map's parts (`conv_brick(planes=...)`).
    """
    m = moments[0] if len(moments) == 1 else torch.cat(tuple(moments), 1)
    n, runs, k, _ = m.shape
    scale = torch.empty((n, k, 2), device=m.device)
    rc = _conv(m).brick_norm(_p(m), _p(scale), _p(w), _p(b), n, runs, k, eps, current_stream())
    _check(rc, "fvm_conv brick_norm")
    return scale


class FusedConv:
    """`conv_fused` with the weights of a module, its output channels zero-padded to a multiple of 8."""

    def __init__(self, conv: nn.Conv2d, *, out: int | None = None, exact: bool = False) -> None:
        """Take the weights of `conv` (of its first `out` output channels); `exact`: see `conv_fused`."""
        w, b = conv.weight.detach()[:out], conv.bias
        self.k = w.shape[0]
        b = None if b is None else b.detach()[:out]
        if pad := -self.k % 8:  # `F.pad` copies in any case
            w, b = F.pad(w, (0, 0) * 3 + (0, pad)), None if b is None else F.pad(b, (0, pad))
        self.w, self.b = w.half().contiguous(memory_format=_CL), None if b is None else b.half()
        self.exact, self.geometry = exact, {"padding": conv.padding, "stride": conv.stride, "dilation": conv.dilation}

    def __call__(
        self, x: torch.Tensor, *, act: int = LEAKY, res: torch.Tensor | None = None, **geometry: tuple[int, int]
    ) -> torch.Tensor:
        """`act(conv(x) + res)`; `geometry`: another `padding` / `stride` than the module's."""
        at: Any = self.geometry | geometry
        res = None if res is None else res.half()
        return conv_fused(x.half(), self.w, self.b, res, act=act, exact=self.exact, **at)[:, : self.k]


def deconv_weight(w: torch.Tensor, stride: Sequence[int], phases: Sequence[tuple[int, int]] = ()) -> torch.Tensor:
    """The filters of `fvm_deconv.cu` for the weight `[C, K, *size]` of a transposed conv.

    `[phases * K, C, *taps]`, the first padded to a multiple of 8. `phases`: a range of 0 .. stride for each axis (all),
    each with `taps = (size - its first) / stride` rounded up: tap i of phase j is the filter's row
    `j + stride * (taps - 1 - i)`, zero beyond its end.
    """
    c, k, *size = w.shape
    nd = len(size)
    axes = list(zip(size, stride, phases or [(0, s) for s in stride], strict=True))
    w = F.pad(w, [v for t, s, _ in reversed(axes) for v in (0, -t % s)])
    w = w.reshape(c, k, *(v for t, s, _ in axes for v in (-(-t // s), s)))
    at = [v for t, s, (a, b) in axes for v in (slice(-((a - t) // s)), slice(a, b))]
    w = w[(slice(None), slice(None), *at)]
    dims, js = range(2, 2 + 2 * nd, 2), range(3, 3 + 2 * nd, 2)
    w = w.flip(*dims).permute(*js, 1, 0, *dims).flatten(0, nd)
    w = F.pad(w, (0, 0) * (nd + 1) + (0, -len(w) % 8))
    return w.contiguous(memory_format=_CL if nd == 2 else torch.channels_last_3d)  # noqa: PLR2004


class Deconv:
    """A transposed conv (groups 1, dilation 1) of fp16 maps or volumes in one pass (`fvm_deconv.cu`).

    Attributes:
        parts: Its filters (`deconv_weight`) for some phases of each axis: one launch for all of them. Where the stride
            does not divide the size (3 / 2), the last phases of the first two axes have a tap less and their own
            launches (RTX 5060 Ti: 25-35 % faster than with zeros for it).
        cudnn: cuDNN computes it, `parts` hold only its own weight, and `epilogue` adds the rest: on a Jetson Orin for
            4 x 4 with stride 2 and 256 or more channels on both sides. Orin Nano, against our kernel: 1536 -> 1024
            channels at 128 x 96 76 -> 50 ms, 512 -> 512 at 128 x 128 18.5 -> 13.6, 256 -> 256 at 32 x 24 0.23 -> 0.21.
            With fewer channels and for 2 x 2 ours takes 0.3 to 0.9 x the time.
    """

    def __init__(
        self,
        w: torch.Tensor,
        padding: Sequence[int],
        stride: Sequence[int],
        output_padding: Sequence[int] = (),
        *,
        exact: bool = False,
    ) -> None:
        """Take the weight `[C, K, *size]`, for which `fits` is true; `exact`: see `conv_fused`."""
        if not self.fits(w, padding, stride):
            msg = f"Deconv: weight {tuple(w.shape)}, padding {padding}, stride {stride} do not fit"
            raise ValueError(msg)
        self.c, self.k, *self.size = w.shape
        self.padding, self.stride, self.exact = tuple(padding), tuple(stride), exact
        self.output_padding = tuple(output_padding) or (0,) * len(self.size)
        shape = (*self.size, *self.stride) == (4, 4, 2, 2) and min(self.c, self.k) >= 256  # noqa: PLR2004
        self.cudnn = shape and w.is_cuda and _orin(w.get_device())
        if self.cudnn:
            self.parts = [(w.detach().contiguous(memory_format=_CL), ())]
            return
        cuts = [
            [(0, t % s), (t % s, s)] if i < 2 and t > s and t % s else [(0, s)]  # noqa: PLR2004 - the first two axes
            for i, (t, s) in enumerate(zip(self.size, stride, strict=True))
        ]
        self.parts = [(deconv_weight(w.detach(), stride, js), js) for js in itertools.product(*cuts)]

    @staticmethod
    def fits(w: torch.Tensor, padding: Sequence[int], stride: Sequence[int]) -> bool:
        """Whether the kernel takes a weight `[C, K, *size]`: 8 | C, up to 21 taps per phase, less padding than size."""
        sizes = tuple(zip(w.shape[2:], padding, stride, strict=True))
        return w.shape[0] % 8 == 0 and all(p < t <= 21 * s for t, p, s in sizes)

    def __call__(
        self,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        res: torch.Tensor | None = None,
        act: int = 0,
        *,
        scale: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
        after: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`act((conv_transpose(x) + bias) * scale + shift (+ res))`, the terms and `out` as in `conv_fused`."""
        need_act("Deconv", act, TANH)
        cl = _volume_or_image(x)[0]
        x = x.contiguous(memory_format=cl)
        x = x.clone() if x.data_ptr() % 16 else x
        n, c, *size = x.shape
        ends = zip(size, self.size, self.padding, self.stride, self.output_padding, strict=True)
        shape = n, self.k, *((i - 1) * s - 2 * p + t + o for i, t, p, s, o in ends)
        y = torch.empty(shape, dtype=_HALF, device=x.device, memory_format=cl) if out is None else out
        res = None if res is None else res.contiguous(memory_format=cl)
        _need_half("Deconv", x=x, weight=self.parts[0][0], bias=bias, residual=res, out=y)
        ldy = _volume_or_image(y)[1]
        ldy *= self.k % 8 > 0 or (ldy % 8 == 0 and y.data_ptr() % 16 == 0)
        fits = c == self.c and ldy and min(shape[2:]) > 0 and all(t is None or t.shape == shape for t in (y, res))
        if not fits or not (bias is None or (bias.shape == (self.k,) and bias.is_contiguous())):
            shapes = [None if t is None else tuple(t.shape) for t in (x, bias, res, y)]
            msg = f"Deconv {(self.c, self.k, *self.size)}: x, bias, residual and out do not fit: {shapes}"
            raise ValueError(msg)
        if self.cudnn:
            del y  # cuDNN's output takes its place
            y = F.conv_transpose2d(x, self.parts[0][0], None, self.stride, self.padding, self.output_padding)
            if bias is res is scale is shift is out is None and not act:
                return y.contiguous(memory_format=cl)
            return epilogue(y, bias, res, act, scale=scale, shift=shift, after=after, out=y if out is None else out)
        flat, one = (0,) * (3 - len(size)), (1,) * (3 - len(size))  # the depth of a map
        ends = *flat, *self.padding, *one, *self.stride, *one, *shape[2:]
        terms = _p(bias), *_affine(self.k, scale, shift), _p(res), y.data_ptr(), act, after, ldy, current_stream()
        for w, js in self.parts:
            k, _, *taps = w.shape
            cfg = tile(n * math.prod(size), k, c, x.get_device(), taps=math.prod(taps)) + EXACT * self.exact
            phases = *flat, *(a for a, _ in js), *one, *(b - a for a, b in js)
            g = (ctypes.c_int * 24)(n, *one, *size, c, self.k, *one, *taps, *ends, *phases)
            rc = _conv(x).deconv(cfg, x.data_ptr(), w.data_ptr(), g, *terms)
            _check(rc, f"fvm_conv deconv cfg {cfg} {tuple(x.shape)} * {(self.c, self.k, *self.size)}")
        return y


def copy_into(out: torch.Tensor, src: torch.Tensor) -> None:
    """`out.copy_(src)` into a channel slice of a channels-last fp16 buffer, as int64 words (22 -> 10 us at 192 ch)."""
    words = src.dtype is out.dtype and src.shape[1] % 4 == 0 and out.storage_offset() % 4 == 0
    words = words and min(src.shape[2:]) > 1  # a side of one pixel may have any stride
    if words and src.is_contiguous(memory_format=_CL):
        out.permute(0, 2, 3, 1).view(torch.int64).copy_(src.permute(0, 2, 3, 1).view(torch.int64))
    else:
        out.copy_(src)


def _volume_or_image(t: torch.Tensor) -> tuple[torch.memory_format, int]:
    """The channels-last format of `t` and its pixel stride in it (0: another layout)."""
    if t.dim() == 4:  # noqa: PLR2004
        return _CL, pixel_stride(t)
    n, c, d, h, w = t.shape
    try:
        return torch.channels_last_3d, pixel_stride(t.view(n, c, d * h, w))
    except RuntimeError:  # the planes do not follow each other
        return torch.channels_last_3d, 0


def epilogue(
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
    res: torch.Tensor | None = None,
    act: int = 0,
    *,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    after: bool = False,
    out: torch.Tensor | None = None,
    affine: tuple[float, float] = (1.0, 0.0),
    times: torch.Tensor | None = None,
) -> torch.Tensor:
    """(act((x + bias) * scale + shift (+ res)) * affine[0] + affine[1]) (* times): `conv_fused`'s epilogue on its own.

    For any number of channels. x and `out` may be channel slices, `out` may be x. Volumes too.
    """
    if not 0 <= act <= TANH:
        _need_rare("epilogue", act, affine, after=after)
    c = x.shape[1]
    cl, ldx = _volume_or_image(x)
    if not ldx:
        x, ldx = x.contiguous(memory_format=cl), c
    y = torch.empty_like(x, memory_format=cl) if out is None else out
    ldy = _volume_or_image(y)[1]
    if res is not None:
        res = res.contiguous(memory_format=cl)
    _need_half("epilogue", x=x, bias=bias, residual=res, out=y)
    fits = ldy and all(t is None or t.shape == x.shape for t in (y, res))
    if not fits or not (bias is None or (bias.shape == (c,) and bias.is_contiguous())):
        shapes = [None if t is None else tuple(t.shape) for t in (x, bias, res, y)]
        msg = f"epilogue: x, bias, residual and out do not fit each other: {shapes}"
        raise ValueError(msg)
    if not x.numel():
        return y
    pitch = 0
    if times is not None:
        times, pitch = _times(times, tuple(x.shape), cl, 1)
    ptrs = x.data_ptr(), _p(bias), *_affine(c, scale, shift), _p(res), _p(times), y.data_ptr()
    args = fvm_conv.EPILOGUE.pack(*ptrs, x.numel(), c, ldx, ldy, pitch, act, after, *affine)
    _check(_conv(x).epilogue(args, current_stream()), "fvm_conv epilogue")
    return y


def maxpool(
    x: torch.Tensor,
    k: Sequence[int],
    stride: Sequence[int],
    pad: Sequence[int],
    ceil: bool = False,  # noqa: FBT001, FBT002
) -> torch.Tensor:
    """Max pool (PyTorch semantics, -inf padding, no dilation)."""
    if x.dtype != _HALF or x.shape[1] % 8:
        note_fallback("fvm_conv", "maxpool with C % 8 != 0 or not fp16")
        return F.max_pool2d(x, list(k), list(stride), list(pad), 1, ceil)
    x = x.contiguous(memory_format=_CL)
    n, c, h, w = x.shape
    p, q = _osz(h, k[0], stride[0], pad[0], ceil=ceil), _osz(w, k[1], stride[1], pad[1], ceil=ceil)
    y = _empty(n, c, p, q, x)
    if not n:
        return y
    rc = _conv(x).maxpool(
        x.data_ptr(), y.data_ptr(), n, h, w, c, p, q, k[0], k[1], stride[0], stride[1], pad[0], pad[1], current_stream()
    )
    _check(rc, "fvm_conv maxpool")
    return y


def max_pool2d(
    input: torch.Tensor,  # noqa: A002 - torch's name
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0,
    dilation: int | Sequence[int] = 1,
    ceil_mode: bool = False,  # noqa: FBT001, FBT002
    return_indices: bool = False,  # noqa: FBT001, FBT002
) -> Any:  # noqa: ANN401 - a tensor, two with the indices
    """`torch.nn.functional.max_pool2d`, by `maxpool` on channels-last fp16 maps (0.3-0.4 of the time; without NaNs)."""
    k, d = (_pair(v) for v in (kernel_size, dilation))
    s, p = _pair(stride) if stride else k, _pair(padding)
    if return_indices:
        return F.max_pool2d_with_indices(input, k, s, p, d, ceil_mode)
    ours = input.is_cuda and torch.is_inference_mode_enabled() and _cl_slice(input) == input.shape[1] and d == (1, 1)
    ours = ours and 2 * p[0] <= k[0] and 2 * p[1] <= k[1]  # else PyTorch raises
    return maxpool(input, k, s, p, ceil_mode) if ours else torch.max_pool2d(input, k, s, p, d, ceil_mode)


def _pair(v: int | Sequence[int]) -> tuple[int, int]:
    a, b = (v, v) if isinstance(v, int) else (v[0], v[-1])
    return a, b


def input_nhwc8(x: torch.Tensor) -> torch.Tensor:
    """fp32 / fp16 NCHW input (C <= 8) -> fp16 channels-last with the channels zero-padded to 8."""
    x = x.contiguous()
    n, c, h, w = x.shape
    if c > 8:  # noqa: PLR2004
        msg = "input_nhwc8: C <= 8"
        raise ValueError(msg)
    y = _empty(n, 8, h, w, x)
    if not n:
        return y
    rc = _conv(x).input_nhwc8(x.data_ptr(), y.data_ptr(), int(x.dtype == torch.float32), n, c, h * w, current_stream())
    _check(rc, "fvm_conv input_nhwc8")
    return y


# --- token GEMM -------------------------------------------------------------------------------------------------

ACTS = {  # the fused epilogue's codes in PyTorch, in place where it can
    0: lambda y: y,
    RELU: torch.relu_,
    RELU6: lambda y: F.hardtanh(y, 0.0, 6.0, inplace=True),
    SILU: lambda y: F.silu(y, inplace=True),
    HARDSWISH: lambda y: F.hardswish(y, inplace=True),
    GELU: F.gelu,
    GELU_TANH: lambda y: F.gelu(y, approximate="tanh"),
    LEAKY: lambda y: F.leaky_relu(y, 0.2, inplace=True),
    LEAKY_001: lambda y: F.leaky_relu(y, 0.01, inplace=True),
    SIGMOID: torch.sigmoid_,
    TANH: torch.tanh_,
    MISH: F.mish,
}


def apart(y: torch.Tensor, res: torch.Tensor, act: int = 0, affine: tuple[float, float] = (1.0, 0.0)) -> torch.Tensor:
    """act(y + res) * affine[0] + affine[1] in passes of their own, for a residual that is not of y's shape."""
    y = y + res
    return F.leaky_relu_(y, affine[0]) if act == SLOPE else ACTS[act](y).mul_(affine[0]).add_(affine[1])


def _lin_cublas(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, res: torch.Tensor | None, act: int
) -> torch.Tensor:
    y = torch_linear(x, w.view(w.shape[0], x.shape[-1]), b)
    return ACTS[act](y if res is None else y.add_(res.reshape(y.shape)))  # the fused epilogue's order: act(. + res)


def lin(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None = None,
    res: torch.Tensor | None = None,
    act: int = 0,
    out: torch.Tensor | None = None,
    *,
    exact: bool = False,
    times: torch.Tensor | None = None,
) -> torch.Tensor:
    """act(x @ w^T + b (+ res)) (* times) as one fused GEMM, w `[N, K]` or `[N, K, 1, 1]`, N and K multiples of 8.

    `out`: `[M, N]` rows to write, e.g. a column slice of a wider matrix (x may be one too). `exact`: see `conv_fused`.
    On a Jetson Orin every shape is timed once on cuBLAS and a few fused tiles and runs the fastest (`_timed_cfg`).
    """
    if not 0 <= act <= TANH:
        _need_rare("lin", act)
    if x.is_cuda and out is times is None:
        plain, timed = res is None and not act, _lin_timed(x.device)
        if (plain or not timed) and by_cublas(x.get_device(), x.numel() * w.shape[0], x.shape[-1], plain=plain):
            return _lin_cublas(x, w, b, res, act)  # PyTorch's own epilogues: less host time than our second launch
        if timed:
            cfg = _timed_cfg(x, w, b, res, act)
            return _lin_cublas(x, w, b, res, act) if cfg == _CUBLAS else _lin_fused(x, w, b, res, act, cfg)
    return _lin_fused(x, w, b, res, act, out=out, exact=exact, times=times)


_LIN_TIMED = {(8, 7)}  # compute capabilities whose GEMM path is timed per shape (`lin`): Jetson Orin
_TIMED: dict[int, bool] = {}
_CHOICE: dict[tuple[int, ...], int] = {}  # (device, rows, K, N, bias, residual, act) -> fused tile cfg or _CUBLAS
_CUBLAS = -2
# Fused tile configs timed besides the shape rule's (-1): 128x128 on 64x64 warps, 64x128, 256x128. Orin Nano, ViT-B
# GEMMs of 2880 rows (ms, fp32 accumulation; rule / best / cuBLAS + epilogue): qkv 1.50 / 1.09 (cfg 9) / 1.31,
# proj 0.57 / 0.45 (cfg 9) / 0.58, fc1 + GELU 2.35 / 1.89 (cfg 10) / 1.69, fc2 1.93 / 1.33 (cfg 11) / 1.71.
_TIMED_CFGS = (-1, ACC32 + 9, ACC32 + 10, ACC32 + 11)


def _lin_timed(dev: torch.device) -> bool:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _TIMED:
        _TIMED[i] = compute_capability(i) in _LIN_TIMED
    return _TIMED[i]


def _timed_cfg(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, res: torch.Tensor | None, act: int) -> int:
    """The fastest of cuBLAS + epilogue (`_CUBLAS`) and the fused GEMM's `_TIMED_CFGS` at this shape.

    Timed on the shape's first call, then cached. On a Jetson Orin fp32 accumulation runs at the fp16-accumulate
    rate, so the fused kernel's only edge is the epilogue launch it saves, and both cuBLAS's and the shape rule's tile
    choices win at some shapes and lose at others with no size rule (ViT-B GEMMs: from 0.47x to 1.42x). During a CUDA
    graph capture an untimed shape keeps the fused kernel on the shape rule's tile. So does a GEMM in two parts of its
    rows (`bulk_rows`): its launches cost less in a graph than when they are timed.
    """
    dev = x.device.index if x.device.index is not None else torch.cuda.current_device()
    k = x.shape[-1]
    key = (dev, x.numel() // k, k, w.shape[0], b is not None, res is not None, act)
    hit = _CHOICE.get(key)
    if hit is not None:
        return hit
    if torch.cuda.is_current_stream_capturing() or bulk_rows(key[1], key[3], k, dev) < key[1]:
        return -1

    def ms(f: Callable[[], torch.Tensor]) -> float:
        f()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(3):
            f()
        e.record()
        e.synchronize()
        return s.elapsed_time(e)

    times = {c: ms(lambda c=c: _lin_fused(x, w, b, res, act, c)) for c in _TIMED_CFGS}
    times[_CUBLAS] = ms(lambda: _lin_cublas(x, w, b, res, act))
    _CHOICE[key] = min(times, key=times.__getitem__)
    return _CHOICE[key]


def _aligned_rows(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """The rows `x` and their stride, copied where the fused GEMM cannot read them in place."""
    ldx = x.stride(0)
    if len(x) == 1 or x.stride(1) != 1 or ldx < x.shape[1] or ldx % 8 or x.data_ptr() % 16:
        return x.clone(memory_format=torch.contiguous_format), x.shape[1]
    return x, ldx


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """`t` packed and at a multiple of 16 bytes: itself or a copy."""
    t = t.contiguous()
    return t.clone() if t.data_ptr() % 16 else t


def _out_stride(y: torch.Tensor, m: int, n: int) -> int:
    """The row stride of `lin`'s `out`."""
    ldy = max(n, y.stride(0))
    if y.shape != (m, n) or y.dtype is not _HALF or y.stride(1) != 1 or ldy % 8 or y.data_ptr() % 16:
        msg = f"lin: out {tuple(y.shape)} {y.dtype} is not {m} aligned rows of {n} float16"
        raise ValueError(msg)
    return ldy


def _lin_operands(
    m: int, n: int, b: torch.Tensor | None, res: torch.Tensor | None, times: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The residual and the factors as aligned rows; ValueError for another dtype or a bias that does not fit."""
    if res is not None:
        res = _aligned(res.reshape(m, n))
    if times is not None:
        times = _aligned(times.reshape(m, n))
        _need_half("lin", factors=times)
    if (b is not None and b.dtype is not _HALF) or (res is not None and res.dtype is not _HALF):
        _need_half("lin", bias=b, residual=res)
    if b is not None and (b.shape != (n,) or not b.is_contiguous()):
        msg = f"lin: bias {tuple(b.shape)} is not {n} packed values"
        raise ValueError(msg)
    return res, times


def _lin_parts(
    h: int,
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    act: int,
    y: torch.Tensor,
    *more: torch.Tensor | None,
    exact: bool,
) -> None:
    """`_lin_fused` of the first `h` rows and of the others into `y`, `more`: the residual and the factors."""
    for at in (slice(h), slice(h, len(x))):
        res, times = (None if t is None else t[at] for t in more)
        _lin_fused(x[at], w, b, res, act, out=y[at], exact=exact, times=times)


def _lin_fused(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    res: torch.Tensor | None,
    act: int,
    cfg: int = -1,
    out: torch.Tensor | None = None,
    *,
    exact: bool = False,
    times: torch.Tensor | None = None,
) -> torch.Tensor:
    sh, k, n = x.shape, x.shape[-1], w.shape[0]
    m = x.numel() // k
    x, ldx = (x, k) if x.is_contiguous() and not x.data_ptr() % 16 else _aligned_rows(x.reshape(m, k))
    if not (x.dtype is w.dtype is _HALF and w.shape[1] == k and w.is_contiguous()):
        msg = f"lin: x {tuple(sh)} {x.dtype}, weight {tuple(w.shape)} {w.dtype}: both must be float16 and packed"
        raise ValueError(msg)
    res, times = _lin_operands(m, n, b, res, times)
    if cfg < 0 and x.is_contiguous() and (h := bulk_rows(m, n, k, x.get_device())) < m:
        y = x.new_empty((*sh[:-1], n)) if out is None else out
        _lin_parts(h, x.view(m, k), w, b, act, y.view(m, n), res, times, exact=exact)
        return y
    weight: torch.Tensor | None = w
    step = columns(m, n, k, x.get_device()) if cfg < 0 and res is times is None else n
    if cfg < 0:
        cfg = tile(m, n, k, x.get_device()) + EXACT * exact
        x, weight, b = products(x, w.view(n, k), b, m)
    y, ldy = (x.new_empty((*sh[:-1], n)), n) if out is None else (out, _out_stride(out, m, n))
    step = n if weight is None else step
    for i in range(0, n, step):
        ptrs = [x.data_ptr(), _p(weight), _p(b), 0, 0, _p(res), y.data_ptr(), 0, 0, _p(times)]
        if i:  # only without `res` and `times`
            ptrs = [p and p + 2 * i * at for p, at in zip(ptrs, (0, k, 1, 0, 0, 0, 1, 0, 0, 0), strict=True)]
        part = min(step, n - i)
        args = fvm_conv.FUSED.pack(
            *ptrs, cfg, 1, m, 1, k, part, 1, 1, 0, 0, 1, 1, 1, 1, act, 0, ldx, ldy, 0, 1, n, 1.0, 0.0
        )
        if rc := _conv(x).conv_fused(args, current_stream()):
            _check_fused(rc, f"fvm_conv conv_fused cfg {cfg}, {m} rows @ w {tuple(w.shape)}")
    return y


def lin_fits(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None, step: int = 8) -> bool:
    """Whether `lin` takes `x @ w^T + b`: float16 on CUDA, N and K multiples of `step`, no gradients.

    With `step` 8 also a packed weight and bias at multiples of 16 bytes; `_lin_twin` and `_lin_pairs` copy them.
    """
    if not (x.is_cuda and x.dtype is w.dtype is _HALF and x.numel()) or torch.is_grad_enabled():
        return False
    if w.ndim != 2 or (w.shape[0] | w.shape[1]) % step:  # noqa: PLR2004 - `F.linear` takes a vector too
        return False
    if b is not None and (b.dtype is not _HALF or b.shape != w.shape[:1]):
        return False
    return step == _PAIR or all(t.is_contiguous() and not t.data_ptr() % 16 for t in (w, b) if t is not None)


_PAIR = 4  # two rows of 4 i channels are one row of whole 16-byte vectors
_PAIR_ROWS = 1 << 14  # pairs per GEMM: 262144 rows of 180 channels at once 1113 us, in these blocks 680 (cuBLAS 879)
_PAIR_MIN = 40000, 1 << 29  # N * K and multiply-adds: below, or for N < K, `_lin_twin` beats `_lin_pairs`
_LINEAR_MIN = 1 << 24  # multiply-adds: below, both GEMMs take a few us and `F.linear` is launched ~4 us faster
_REPLAYED_MIN = 1 << 21, 512  # multiply-adds or N where the launch does not count: 1.1-5 times as fast as cuBLAS


def linear(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None = None,
    res: torch.Tensor | None = None,
    *,
    act: int = 0,
    out: torch.Tensor | None = None,
    every: bool = False,
    exact: bool = False,
    times: torch.Tensor | None = None,
) -> torch.Tensor:
    """act(F.linear (+ res)) (* times), as the fused GEMM where `lin_fits` and the product is not tiny.

    Under float16 autocast too. `out`: the packed output of 2-D `x`, without `res` or `times` (tensors like the output).
    `every`: small products too, for models with CUDA graphs. `exact`: see `conv_fused`; small products always are.
    """
    if not 0 <= act <= TANH:
        _need_rare("linear", act)
    work, n = x.numel() * w.shape[0], w.shape[0]
    if not res is times is None:
        if res is not None and res.shape != (*x.shape[:-1], n):
            y = apart(linear(x, w, b, every=every, exact=exact), res, act)
        elif (act <= TANH or times is None) and (
            (fits := lin_fits(x, w, b)) or (work >= _LINEAR_MIN and _pairs_fit(x, w, b))
        ):
            return (lin if fits else _lin_twin)(x, w, b, res=res, act=act, exact=exact, times=times)
        else:
            y = linear(x, w, b)
            y = ACTS[act](y if res is None else y.add_(res))
        return y if times is None else y.mul_(times)
    if work >= _LINEAR_MIN or (every and (work >= _REPLAYED_MIN[0] or n >= _REPLAYED_MIN[1])):
        if (
            x.dtype is not _HALF
            and x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") is _HALF
        ):
            x = x.half()
        if lin_fits(x, w, b):
            return lin(x, w, b, act=act, out=out, exact=exact or work < _LINEAR_MIN)
        if _pairs_fit(x, w, b):
            pairs = n >= w.shape[1] and w.numel() >= _PAIR_MIN[0] and work >= _PAIR_MIN[1]
            return (_lin_pairs if pairs else _lin_twin)(x, w, b, act, out, exact=exact or work < _LINEAR_MIN)
    if out is None:
        return ACTS[act](torch_linear(x, w, b))
    y = torch.mm(x, w.t(), out=out) if b is None else torch.addmm(b, x, w.t(), out=out)
    return out.copy_(ACTS[act](y)) if act else y


def _pairs_fit(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None) -> bool:
    if not (x.is_contiguous() and lin_fits(x, w, b, _PAIR)) or x.data_ptr() % 16:
        return False
    return not x.numel() // w.shape[1] % 2 and not _lin_timed(x.device)


def _kept(w: torch.Tensor, b: torch.Tensor | None, name: str, make: Callable[[], tuple[Any, ...]]) -> tuple[Any, ...]:
    """`make()`, kept on `w` as `name` until `w` changes or `b` is another tensor or changes.

    An inference tensor has no version: a change in place goes unnoticed.
    """
    key = [(t.data_ptr(), 0 if t.is_inference() else t._version) for t in (w, b) if t is not None]  # noqa: SLF001
    kept = vars(w).get(name)
    if kept is None or kept[0] != key or kept[1] is not b:  # another tensor may have the address of a freed one
        kept = vars(w)[name] = key, b, make()
    return kept[2]


def _lin_twin(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    act: int,
    out: torch.Tensor | None = None,
    *,
    res: torch.Tensor | None = None,
    exact: bool = False,
    times: torch.Tensor | None = None,
) -> torch.Tensor:
    """`lin` for K or N = 8 i + 4: two rows are one aligned row, the weight stands twice on the diagonal."""
    n, k = w.shape
    wide, bias = _kept(w, b, "_twin", lambda: (torch.block_diag(w, w), None if b is None else torch.cat((b, b))))
    y = x.new_empty((*x.shape[:-1], n)) if out is None else out
    res, times = (None if t is None else t.reshape(-1, 2 * n) for t in (res, times))
    lin(x.view(-1, 2 * k), wide, bias, res, act, y.view(-1, 2 * n), exact=exact, times=times)
    return y


def _lin_pairs(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    act: int,
    out: torch.Tensor | None = None,
    *,
    exact: bool = False,
) -> torch.Tensor:
    """`lin` for K or N = 8 i + 4 (the SR transformers' 60 and 180 channels): two rows are one aligned row.

    The even and the odd rows are a GEMM each, over 4 more input channels (the other row's) with zero weights where K
    is 8 i + 4. Where N is, they leave out the 8 output channels around the row border, which a third GEMM computes.
    """
    n, k = w.shape
    if out is None and not act and by_cublas(x.get_device(), x.numel() * n, k, plain=True):
        return torch_linear(x, w, b)
    k8, n8 = -(-k // 8) * 8, n // 8 * 8

    def parts() -> tuple[Any, ...]:
        even, odd, border = w[:n8].contiguous(), w[n - n8 :].contiguous(), w.new_zeros(8, 2 * k)
        if k8 > k:
            even, odd = F.pad(even, (0, k8 - k)), F.pad(odd, (k8 - k, 0))
        border[:4, :k], border[4:, k:] = w[n - 4 :], w[:4]
        bias = (None,) * 3 if b is None else (b[:n8].clone(), b[n - n8 :].clone(), torch.cat((b[n - 4 :], b[:4])))
        return even, odd, border, bias

    even, odd, border, bias = _kept(w, b, "_pairs", parts)
    y = x.new_empty((*x.shape[:-1], n)) if out is None else out
    for rows, dst in zip(x.view(-1, 2 * k).split(_PAIR_ROWS), y.view(-1, 2 * n).split(_PAIR_ROWS), strict=True):
        lin(rows[:, :k8], even, bias[0], act=act, out=dst[:, :n8], exact=exact)
        lin(rows[:, 2 * k - k8 :], odd, bias[1], act=act, out=dst[:, 2 * n - n8 :], exact=exact)
        if n8 < n:
            lin(rows, border, bias[2], act=act, out=dst[:, n8 : n8 + 8], exact=exact)
    return y


def _linear_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return vars(self)["fused"](x, self.weight, self.bias)


def _half_linear_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return linear(x.half(), self.weight, self.bias)


def half_linears(net: nn.Module) -> None:
    """Run the `nn.Linear`s of a float32 `net` in float16 (`linear`); the norms and sums between them stay float32."""
    for m in net.modules():
        if isinstance(m, nn.Linear):
            override(m.half(), _half_linear_forward)


def fuse_linears(root: object, *, every: bool = False, exact: bool = False) -> None:
    """Route every `nn.Linear` reachable from `root` that has no forward of its own through `linear`.

    A module that multiplies by other weights calls `self.linear`, by default `F.linear`. `every`, `exact`: see
    `linear`; a runner that wants them for its network calls this itself, the later call for all runners leaves those.
    During a model call `F.linear` itself is `linear` (`_core.torch_ops`); this is for the networks of `optimize`, and
    for `shared.activations`.
    """
    fused = functools.partial(linear, every=every, exact=exact) if every or exact else linear
    for mod in reachable(root):
        if getattr(type(mod), "linear", None) is torch_linear:
            vars(mod)["linear"] = fused
        if isinstance(mod, nn.Linear) and "fused" not in vars(mod):
            vars(mod)["fused"] = fused  # `shared.activations.linear_relu` asks
            if type(mod).forward is nn.Linear.forward and "forward" not in vars(mod):
                override(mod, _linear_forward)
