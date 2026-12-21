# ruff: noqa: PLR0913, PLR0917 - the kernel argument lists
"""The `fastforks.kernels.fvm_conv` ops (fused conv, depthwise conv, pools, input packing, token GEMM `lin`).

Split from `ops` so that a kernels backend that only needs fvm_conv imports (and its card lists) only fvm_conv; `ops`
re-exports every name. Conventions as in `ops`: fp16 NCHW tensors in channels-last memory unless noted; `act` codes
0 none, 1 relu, 2 relu6, 3 silu, 4 hardswish, 5 gelu, 6 gelu (tanh).
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.half import cublas_gemms_on, graph_sized_on
from fastforks._core.kernels import current_stream, note_fallback
from fastforks.kernels import fvm_conv

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fastforks.kernels.fvm_conv import FvmLibrary

_CL = torch.channels_last
_HALF = torch.float16
_MAX_DEVICES = 64
_C8 = 8  # the 8-channel stem kernel's input width: `lin` leaves it to `conv_fused`

_LIBS: list[FvmLibrary | None] = [None] * _MAX_DEVICES


def _conv(t: torch.Tensor) -> FvmLibrary:
    d = t.get_device()
    lib = _LIBS[d]
    if lib is None:
        lib = _LIBS[d] = fvm_conv.load(t.device)
    return lib


_SMS = [0] * _MAX_DEVICES


def tile_cfg(m: int, k: int, c: int, taps: int, device: torch.device) -> int:
    """The `conv_fused` tile config of an M x K output, C input channels, `taps` = R * S (-1: the library's rule).

    Measured on 567 conv shapes of 17 CNNs (results/kgap_trt/fvm_tiles): when K fits 128-wide tiles, 128x128 tiles
    (cfg 8) only pay off from 12 waves on, 64x128 (cfg 7) from 1.25 waves (1x1) or 1.5 waves (3x3 and larger), else
    64x64 with 5 stages (cfg 2); the library picks 128x128 from 1 wave. Every 32-deep K-tile config sums in the same
    order, so the choice is bit-exact.
    """
    t = -(-k // 128)
    if c == _C8 or t * 128 > 1.1 * k:
        return -1
    d = device.index or 0
    sms = _SMS[d] or torch.cuda.get_device_properties(d).multi_processor_count
    _SMS[d] = sms
    if -(-m // 128) * t >= 12 * sms:
        return 8
    return 7 if -(-m // 64) * t >= (1.25 if taps == 1 else 1.5) * sms else 2


_ACC32_ARCH = (8, 7)  # Jetson Orin: the fvm_conv build with fp32-accumulating configs
# Every reduction: Orin fp16 accumulation drifts past the goldens from ~1152 products (retinaface), and smaller
# reductions still add up over a deep net (EfficientViT-SAM-L0 with 576: iou_scores p99 0.0075 vs 0.007; with 1 it
# passes). The fp32 configs cost within noise there (yolox-tiny 640 fused: 12.4 ms either way).
ACC32_MIN = 1
_ACC32: list[bool | None] = [None] * _MAX_DEVICES


def acc32_cfg(cfg: int, reduction: int, device: torch.device) -> int:
    """`cfg` + 64 (fp32 accumulation) for a reduction of at least `ACC32_MIN` products on a Jetson Orin, else `cfg`."""
    d = device.index or 0
    on = _ACC32[d]
    if on is None:
        on = _ACC32[d] = torch.cuda.get_device_capability(d) == _ACC32_ARCH
    return cfg + 64 if on and reduction >= ACC32_MIN else cfg


def _check(rc: int, what: str) -> None:
    if rc:
        msg = f"{what} failed (rc {rc})"
        raise RuntimeError(msg)


def _p(t: torch.Tensor | None) -> int | None:
    return None if t is None else t.data_ptr()


def _empty(n: int, c: int, h: int, w: int, like: torch.Tensor) -> torch.Tensor:
    return torch.empty((n, c, h, w), dtype=_HALF, device=like.device, memory_format=_CL)


def _osz(length: int, k: int, s: int, p: int, *, ceil: bool = False) -> int:
    """PyTorch pooling output size (ceil mode: the last window must start inside the input or the left padding)."""
    o = (length + 2 * p - k + s - 1) // s + 1 if ceil else (length + 2 * p - k) // s + 1
    if ceil and (o - 1) * s >= length + p:
        o -= 1
    return o


def _pixel_ld(t: torch.Tensor) -> int:
    """Pixel stride of a channels-last `[N, C, H, W]` view with evenly spaced pixels (e.g. a channel slice), else 0.

    Size-1 dims may carry any stride (PyTorch keeps NCHW strides on 1x1 maps) and are skipped.
    """
    n, c, h, w = t.shape
    s0, s1, s2, s3 = t.stride()
    ld = s3 if w > 1 else s2 if h > 1 else s0 if n > 1 else -(-c // 8) * 8
    ok = ld >= c and (c == 1 or s1 == 1) and (h == 1 or s2 == w * ld) and (n == 1 or s0 == h * w * ld)
    return ld if ok else 0


def _cl_slice(t: torch.Tensor) -> int:
    """Pixel stride of a channels-last fp16 4-D tensor that may be a channel slice of a wider buffer; 0 if not one."""
    if t.dim() != 4 or t.dtype != _HALF:  # noqa: PLR2004
        return 0
    l3 = _pixel_ld(t)
    return l3 if l3 % 8 == 0 and t.data_ptr() % 16 == 0 else 0


def _out_ld(y: torch.Tensor, n: int, k: int, p: int, q: int, what: str) -> int:
    ldy = _pixel_ld(y) if tuple(y.shape) == (n, k, p, q) else 0
    if not (ldy and ldy % 8 == 0 and y.data_ptr() % 16 == 0 and y.dtype == _HALF):
        msg = f"{what}: out must be a 16-byte aligned channels-last fp16 channel slice of shape {(n, k, p, q)}"
        raise ValueError(msg)
    return ldy


# id(weight) -> (weakref to it, version, data_ptr, packed copy). Not a WeakKeyDictionary: its lookups compare keys
# with `==`, which for tensors is elementwise (a hit raised "Boolean value of Tensor ... is ambiguous").
_STEM_C8_W: dict[int, tuple[weakref.ref[torch.Tensor], int, int, torch.Tensor]] = {}


def _stem_c8_drop(key: int, ref: weakref.ref[torch.Tensor]) -> None:
    hit = _STEM_C8_W.get(key)
    if hit is not None and hit[0] is ref:  # a dead weight's entry, not a newer one that reuses the id
        del _STEM_C8_W[key]


def _version(w: torch.Tensor) -> int:
    """`w`'s in-place edit counter; -1 for an inference tensor, which has none (ComfyUI loads weights that way).

    The cache then relies on the storage address alone, and an in-place edit of an inference tensor goes unseen.
    """
    # asked first: raising and catching "Inference tensors do not track version counter" cost ~0.2 ms per call
    return -1 if w.is_inference() else w._version  # noqa: SLF001 - torch's counter


def _stem_c8_weight(w: torch.Tensor) -> torch.Tensor:
    """[K, 8, R, S] -> [K/8][R][S][8 in][8 out] (cached per weight tensor, version and storage)."""
    key = id(w)
    hit = _STEM_C8_W.get(key)
    if hit is not None and hit[0]() is w and hit[1] == _version(w) and hit[2] == w.data_ptr():
        return hit[3]
    k, _, r, s = w.shape
    wt = w.contiguous().view(k // 8, 8, 8, r, s).permute(0, 3, 4, 2, 1).contiguous()
    ref = weakref.ref(w, lambda r, key=key: _stem_c8_drop(key, r))
    _STEM_C8_W[key] = (ref, _version(w), w.data_ptr(), wt)
    return wt


def _need_half(op: str, **ts: torch.Tensor | None) -> None:
    """Raise unless every given tensor is fp16: the kernels read raw fp16 pointers, another dtype would be garbage."""
    bad = [k for k, t in ts.items() if t is not None and t.dtype != _HALF]
    if bad:
        msg = f"{op}: {', '.join(bad)} must be float16"
        raise ValueError(msg)


def _conv_view(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Read an aligned channels-last slice in place, or pack it for the stem and other layouts."""
    ld = _cl_slice(x)
    if ld > x.shape[1] and x.shape[1] != _C8:
        return x, ld
    return x.contiguous(memory_format=_CL), 0


def _conv_impl(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    res: torch.Tensor | None,
    padding: Sequence[int],
    stride: Sequence[int],
    act: int,
    cfg: int,
    out: torch.Tensor | None,
) -> torch.Tensor:
    # Packed inputs already have the kernel's default pixel stride. Only inspect
    # individual strides and alignment when a channel slice is possible.
    ldx = 0
    if not x.is_contiguous(memory_format=_CL):
        x, ldx = _conv_view(x)
    if not w.is_contiguous(memory_format=_CL):
        msg = "conv_fused: weight must be channels-last"
        raise ValueError(msg)
    if (
        x.dtype is not _HALF
        or w.dtype is not _HALF
        or (bias is not None and bias.dtype is not _HALF)
        or (res is not None and res.dtype is not _HALF)
    ):
        _need_half("conv_fused", x=x, weight=w, bias=bias, residual=res)
    if res is not None:
        res = res.contiguous(memory_format=_CL)
    n, c, h, wd = x.shape
    k, _, r, s = w.shape
    ph, pw = padding
    sh, sw = stride
    p, q = (h + 2 * ph - r) // sh + 1, (wd + 2 * pw - s) // sw + 1
    if out is not None:
        y, ldy = out, _out_ld(out, n, k, p, q, "conv_fused")
    else:
        y, ldy = _empty(n, k, p, q, x), k
    st = current_stream()
    if c == 8 and k <= 16 and res is None and out is None and cfg < 0:  # noqa: PLR2004 - direct 8-channel stem kernel
        wt = _stem_c8_weight(w)
        rc = _conv(x).stem_c8(
            x.data_ptr(), wt.data_ptr(), _p(bias), y.data_ptr(), n, h, wd, k, r, s, ph, pw, sh, sw, act, st
        )
        _check(rc, "fvm_conv stem_c8")
        return y
    if res is not None and res.shape != y.shape:
        msg = f"conv_fused: residual {tuple(res.shape)} vs output {tuple(y.shape)}"
        raise ValueError(msg)
    if cfg < 0:
        cfg = tile_cfg(n * p * q, k, c, r * s, x.device)
    cfg = acc32_cfg(cfg, c * r * s, x.device)
    rc = _conv(x).conv_fused(
        cfg,
        x.data_ptr(),
        w.data_ptr(),
        _p(bias),
        _p(res),
        y.data_ptr(),
        n,
        h,
        wd,
        c,
        k,
        r,
        s,
        ph,
        pw,
        sh,
        sw,
        act,
        ldx,
        ldy,
        st,
    )
    if rc:
        _check(rc, f"fvm_conv conv_fused cfg {cfg} x {tuple(x.shape)} w {tuple(w.shape)}")
    return y


def conv_fused(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    res: torch.Tensor | None,
    padding: Sequence[int],
    stride: Sequence[int],
    act: int,
    cfg: int = -1,
) -> torch.Tensor:
    """act(conv(x, w) + bias (+ res)); w `[K, C, R, S]` channels-last; cfg -1 = tile config by the shape rule."""
    return _conv_impl(x, w, bias, res, padding, stride, act, cfg, None)


def conv_fused_into(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    res: torch.Tensor | None,
    padding: Sequence[int],
    stride: Sequence[int],
    act: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """`conv_fused` written into `out` (a channel slice of a channels-last buffer); returns `out`."""
    return _conv_impl(x, w, bias, res, padding, stride, act, -1, out)


def copy_into(out: torch.Tensor, src: torch.Tensor) -> None:
    """`out.copy_(src)` into a channel slice of a channels-last fp16 buffer, as int64 words (22 -> 10 us at 192 ch)."""
    if src.is_contiguous(memory_format=_CL) and src.shape[1] % 4 == 0 and out.storage_offset() % 4 == 0:
        out.permute(0, 2, 3, 1).view(torch.int64).copy_(src.permute(0, 2, 3, 1).view(torch.int64))
    else:
        out.copy_(src)


def affine_act(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, act: int) -> torch.Tensor:
    """act(x * scale[c] + shift[c]) (fp32 scale / shift); x may be a channel slice; packed output."""
    n, c, h, w = x.shape
    ldx = _cl_slice(x)
    if not ldx:
        x = x.contiguous(memory_format=_CL)
        ldx = c
    if x.dtype != _HALF or c % 8 or scale.dtype != torch.float32:
        msg = "affine_act: fp16 x with C % 8 == 0 and fp32 scale / shift"
        raise ValueError(msg)
    y = _empty(n, c, h, w, x)
    rc = _conv(x).affine_act(
        x.data_ptr(), scale.data_ptr(), shift.data_ptr(), y.data_ptr(), n * h * w, c, ldx, act, current_stream()
    )
    _check(rc, "fvm_conv affine_act")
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
    rc = _conv(x).maxpool(
        x.data_ptr(), y.data_ptr(), n, h, w, c, p, q, k[0], k[1], stride[0], stride[1], pad[0], pad[1], current_stream()
    )
    _check(rc, "fvm_conv maxpool")
    return y


def avgpool(
    x: torch.Tensor,
    k: Sequence[int],
    stride: Sequence[int],
    pad: Sequence[int],
    count_include_pad: bool = True,  # noqa: FBT001, FBT002
) -> torch.Tensor:
    """Average pool (PyTorch semantics, no ceil mode)."""
    if x.dtype != _HALF or x.shape[1] % 8:
        note_fallback("fvm_conv", "avgpool with C % 8 != 0 or not fp16")
        return F.avg_pool2d(x, list(k), list(stride), list(pad), False, count_include_pad)  # noqa: FBT003
    x = x.contiguous(memory_format=_CL)
    n, c, h, w = x.shape
    p, q = (h + 2 * pad[0] - k[0]) // stride[0] + 1, (w + 2 * pad[1] - k[1]) // stride[1] + 1
    y = _empty(n, c, p, q, x)
    rc = _conv(x).avgpool(
        x.data_ptr(),
        y.data_ptr(),
        n,
        h,
        w,
        c,
        k[0],
        k[1],
        stride[0],
        stride[1],
        pad[0],
        pad[1],
        int(count_include_pad),
        current_stream(),
    )
    _check(rc, "fvm_conv avgpool")
    return y


def dwconv(
    x: torch.Tensor,
    w_rsc: torch.Tensor,
    bias: torch.Tensor | None,
    stride: Sequence[int],
    padding: Sequence[int],
    act: int,
) -> torch.Tensor:
    """Depthwise conv, fp32 accumulation; w_rsc `[R, S, C]` contiguous."""
    x = x.contiguous(memory_format=_CL)
    _need_half("dwconv", weight=w_rsc, bias=bias)
    if x.dtype != _HALF or x.shape[1] % 8 or not w_rsc.is_contiguous():
        msg = "dwconv: fp16 x with C % 8 == 0 and a contiguous [R, S, C] weight"
        raise ValueError(msg)
    n, c, h, w = x.shape
    r, s = w_rsc.shape[0], w_rsc.shape[1]
    p, q = (h + 2 * padding[0] - r) // stride[0] + 1, (w + 2 * padding[1] - s) // stride[1] + 1
    y = _empty(n, c, p, q, x)
    rc = _conv(x).dwconv(
        x.data_ptr(),
        w_rsc.data_ptr(),
        _p(bias),
        y.data_ptr(),
        n,
        h,
        w,
        c,
        r,
        s,
        stride[0],
        stride[1],
        padding[0],
        padding[1],
        act,
        current_stream(),
    )
    _check(rc, "fvm_conv dwconv")
    return y


def input_nhwc8(x: torch.Tensor) -> torch.Tensor:
    """fp32 / fp16 NCHW input (C <= 8) -> fp16 channels-last with the channels zero-padded to 8."""
    x = x.contiguous()
    n, c, h, w = x.shape
    if c > 8:  # noqa: PLR2004
        msg = "input_nhwc8: C <= 8"
        raise ValueError(msg)
    y = _empty(n, 8, h, w, x)
    rc = _conv(x).input_nhwc8(x.data_ptr(), y.data_ptr(), int(x.dtype == torch.float32), n, c, h * w, current_stream())
    _check(rc, "fvm_conv input_nhwc8")
    return y


# --- token GEMM -------------------------------------------------------------------------------------------------

LIN_MAX_ROWS = 2048  # residual GEMMs with fewer rows (batch * tokens) and ...
LIN_MIN_WORK = 1 << 29  # ... at least this many multiply-adds (rows * K * N) run cuBLAS + add
LIN_GRAPH_ROWS = 600  # inside `graph_sized()` (opt-in): GEMMs with at most this many rows run cuBLAS + epilogue

_ACTS = {  # the fused epilogue's codes (module docstring)
    0: lambda y: y,
    1: F.relu,
    2: F.relu6,
    3: F.silu,
    4: F.hardswish,
    5: F.gelu,
    6: lambda y: F.gelu(y, approximate="tanh"),
}


def _lin_cublas(
    x: torch.Tensor, w4: torch.Tensor, b: torch.Tensor | None, res: torch.Tensor | None, act: int
) -> torch.Tensor:
    y = F.linear(x, w4.reshape(w4.shape[0], x.shape[-1]), b)
    return _ACTS[act](y if res is None else y + res.reshape(y.shape))  # the fused epilogue's order: act(. + res)


def lin(
    x: torch.Tensor, w4: torch.Tensor, b: torch.Tensor | None, res: torch.Tensor | None = None, act: int = 0
) -> torch.Tensor:
    """act(x @ w^T + b (+ res)) through the fused conv (1x1 conv over [1, K, M, 1], fp16 accumulate).

    Per-shape dispatch (documented on the cards): a GEMM with a residual, fewer than `LIN_MAX_ROWS` rows and at least
    `LIN_MIN_WORK` multiply-adds runs as `F.linear` + add. There the fused CUTLASS tile grid is too coarse for the GPU
    (e.g. SigLIP-so400m 378, 729 rows: attention projection 35.2 vs 38.8 us, MLP down-projection 97 vs 121 us on an
    RTX 5060 Ti) while the extra add launch is negligible. Smaller GEMMs are launch bound and the fused kernel saves a
    launch (DeiT-B 224: 2.88 vs 3.61 ms), larger ones favour the fused kernel (up to 1.7x from 4096 rows).

    Two opt-in dispatches, off unless the runner enters the context (no other runner's GEMMs change): inside
    `fastforks._core.half.graph_sized()` a GEMM of at most `LIN_GRAPH_ROWS` rows runs as `F.linear` + epilogue
    (in a replayed CUDA graph the launches cost nothing and cuBLAS wins there; `shared.libnet.features.Kernels`
    enters it for every call small enough for a graph, eager or captured, so the two agree); inside
    `fastforks._core.half.cublas_gemms()` every GEMM does. cuBLAS accumulates as the caller's flag says. On a Jetson
    Orin every other shape is timed once on cuBLAS and a few fused tile configs and runs the fastest (`_timed_cfg`).
    """
    sh = x.shape
    k = sh[-1]
    x2 = x.reshape(-1, k)
    m = x2.shape[0]
    if x.is_cuda and (
        cublas_gemms_on()
        or (res is not None and act == 0 and m < LIN_MAX_ROWS and m * k * w4.shape[0] >= LIN_MIN_WORK)
        or (m <= LIN_GRAPH_ROWS and graph_sized_on())
    ):
        # cuBLAS: faster there (coarse fused tile grid; no launch cost in a graph), or asked for; accumulates as
        # the cuBLAS flag says (fp16 inside `fp16_accumulate`). A dispatch, not a fallback.
        return _lin_cublas(x, w4, b, res, act)
    if x.is_cuda and _lin_timed(x.device):
        cfg = _timed_cfg(x, w4, b, res, act)
        return _lin_cublas(x, w4, b, res, act) if cfg == _CUBLAS else _lin_fused(x, w4, b, res, act, cfg)
    return _lin_fused(x, w4, b, res, act)


_LIN_TIMED = {(8, 7)}  # compute capabilities whose GEMM path is timed per shape (`lin`): Jetson Orin
_TIMED: dict[int, bool] = {}
_CHOICE: dict[tuple[int, ...], int] = {}  # (device, rows, K, N, bias, residual, act) -> fused tile cfg or _CUBLAS
_CUBLAS = -2
# Fused tile configs timed besides the shape rule's (-1): 128x128 on 64x64 warps, 64x128, 256x128. Orin Nano, ViT-B
# GEMMs of 2880 rows (ms, fp32 accumulation; rule / best / cuBLAS + epilogue): qkv 1.50 / 1.09 (cfg 0) / 1.31,
# proj 0.57 / 0.45 (cfg 0) / 0.58, fc1 + GELU 2.35 / 1.89 (cfg 3) / 1.69, fc2 1.93 / 1.33 (cfg 6) / 1.71.
_TIMED_CFGS = (-1, 0, 3, 6)


def _lin_timed(dev: torch.device) -> bool:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _TIMED:
        _TIMED[i] = torch.cuda.get_device_capability(i) in _LIN_TIMED
    return _TIMED[i]


def _timed_cfg(x: torch.Tensor, w4: torch.Tensor, b: torch.Tensor | None, res: torch.Tensor | None, act: int) -> int:
    """The fastest of cuBLAS + epilogue (`_CUBLAS`) and the fused GEMM's `_TIMED_CFGS` at this shape.

    Timed on the shape's first call, then cached. On a Jetson Orin fp32 accumulation runs at the fp16-accumulate
    rate, so the fused kernel's only edge is the epilogue launch it saves, and both cuBLAS's and the shape rule's tile
    choices win at some shapes and lose at others with no size rule (ViT-B GEMMs: from 0.47x to 1.42x). During a CUDA
    graph capture an untimed shape keeps the fused kernel on the shape rule's tile.
    """
    dev = x.device.index if x.device.index is not None else torch.cuda.current_device()
    k = x.shape[-1]
    key = (dev, x.numel() // k, k, w4.shape[0], b is not None, res is not None, act)
    hit = _CHOICE.get(key)
    if hit is not None:
        return hit
    if torch.cuda.is_current_stream_capturing():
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

    times = {c: ms(lambda c=c: _lin_fused(x, w4, b, res, act, c)) for c in _TIMED_CFGS}
    times[_CUBLAS] = ms(lambda: _lin_cublas(x, w4, b, res, act))
    _CHOICE[key] = min(times, key=times.__getitem__)
    return _CHOICE[key]


def _lin_fused(
    x: torch.Tensor, w4: torch.Tensor, b: torch.Tensor | None, res: torch.Tensor | None, act: int, cfg: int = -1
) -> torch.Tensor:
    sh = x.shape
    k = sh[-1]
    x2 = x.reshape(-1, k)
    m = x2.shape[0]
    kk = w4.shape[0]
    if (  # the common case (contiguous fp16 rows, channels-last 1x1 weight): the fused conv on the rows directly
        k != _C8
        and x2.dtype is _HALF
        and w4.dtype is _HALF
        and x2.is_contiguous()
        and w4.is_contiguous(memory_format=_CL)
        and w4.shape[1] == k
        and (b is None or b.dtype is _HALF)
        and (res is None or (res.dtype is _HALF and res.is_contiguous() and res.numel() == m * kk))
    ):
        y = torch.empty((m, kk), dtype=_HALF, device=x.device)
        cfg = acc32_cfg(cfg, k, x.device)
        rc = _conv(x).conv_fused(
            cfg,
            x2.data_ptr(),
            w4.data_ptr(),
            _p(b),
            _p(res),
            y.data_ptr(),
            1,
            m,
            1,
            k,
            kk,
            1,
            1,
            0,
            0,
            1,
            1,
            act,
            0,
            kk,
            current_stream(),
        )
        if rc:
            _check(rc, f"fvm_conv conv_fused cfg {cfg} x {(1, k, m, 1)} w {tuple(w4.shape)}")
        return y.view(*sh[:-1], kk)
    r = None if res is None else res.reshape(m, -1).view(1, m, 1, -1).permute(0, 3, 1, 2)
    y = conv_fused(x2.view(1, m, 1, k).permute(0, 3, 1, 2), w4, b, r, [0, 0], [1, 1], act, cfg)
    return y.permute(0, 2, 3, 1).reshape(*sh[:-1], -1)
