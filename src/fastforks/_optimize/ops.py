# ruff: noqa: PLR0913, PLR0917 - the kernel argument lists
"""Tensor-level ops on the fast-vision-models kernel libraries (`fastforks.kernels.fvm_*`), for the kernels passes.

Each op does what the fast-vision-models torch host function did: shape / layout checks, the channel-slice detection
(a channel slice of a channels-last buffer is read or written in place), output allocation, and the same routing to
the plain-PyTorch op (or another kernel) for the cases the kernel does not cover; numerics are those of the
fast-vision-models `cuda-kernels` tier. Tensors are fp16 NCHW in channels-last memory unless noted; `act`: the codes of
`conv_ops` up to GELU_TANH.

The ops are plain Python functions (fx `call_function` targets of the rewritten graphs).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks._core.kernels import current_stream
from fastforks.kernels import dw_conv, fvm_conv, fvm_extra, fvm_mb, fvm_r3
from fastforks.kernels._gemm import need_act

from .conv_ops import (  # the fvm_conv ops (re-exported: `ops.conv_fused` etc.)
    _CL,
    _HALF,
    _MAX_DEVICES,
    GELU,  # noqa: F401 - re-exported
    GELU_TANH,
    HARDSWISH,
    RELU,  # noqa: F401 - re-exported
    _check,
    _empty,
    _osz,
    _out_ld,
    _p,
    conv_fused,
    dwconv,  # noqa: F401 - re-exported
    epilogue,
    input_nhwc8,  # noqa: F401 - re-exported
    maxpool,  # noqa: F401 - re-exported
    rsc,  # noqa: F401 - re-exported
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks.kernels.fvm_conv import FvmLibrary


STEM_K = (16, 24, 32, 40, 48, 64)  # output channels of the direct stem kernels


_LIBS: dict[str, list[FvmLibrary | None]] = {n: [None] * _MAX_DEVICES for n in ("r3", "mb", "extra")}
_MODULES = {"r3": fvm_r3, "mb": fvm_mb, "extra": fvm_extra}


def _lib(name: str, t: torch.Tensor) -> FvmLibrary:
    d = t.get_device()
    cache = _LIBS[name]
    lib = cache[d]
    if lib is None:
        lib = cache[d] = _MODULES[name].load(t.device)
    return lib


def libraries(device: torch.device) -> list[str]:
    """Load the libraries on `device`; returns their tags.

    Raises:
        KernelUnavailableError: A library has no usable binary for this GPU / driver.
    """
    return [m.load(device).tag for m in (fvm_conv, dw_conv, fvm_r3, fvm_mb, fvm_extra)]


# --- fvm_r3 -----------------------------------------------------------------------------------------------------


def gconv(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    stride: Sequence[int],
    pad: Sequence[int],
    groups: int,
    act: int,
    cfg: int = -1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Grouped conv on tensor cores; w `[K, GW, R, S]` channels-last. An `act` above HARDSWISH takes a second pass."""
    if not 0 <= act <= HARDSWISH:
        y = gconv(x, w, bias, stride, pad, groups, 0, cfg, out)
        return epilogue(y, act=act, out=y)
    x = x.contiguous(memory_format=_CL)
    if not w.is_contiguous(memory_format=_CL) or x.dtype != _HALF:
        msg = "gconv: fp16 x and a channels-last weight"
        raise ValueError(msg)
    n, c, h, wd = x.shape
    k, gw, r, s = w.shape
    kg = k // groups
    if not (c == gw * groups and k % groups == 0 and gw % 16 == 0 and kg % 16 == 0):
        msg = f"gconv: group shape C {c} K {k} GW {gw} groups {groups}"
        raise ValueError(msg)
    p, q = (h + 2 * pad[0] - r) // stride[0] + 1, (wd + 2 * pad[1] - s) // stride[1] + 1
    if out is not None:
        y, ldy = out, _out_ld(out, n, k, p, q, "gconv")
    else:
        y, ldy = _empty(n, k, p, q, x), k
    rc = _lib("r3", x).gconv2(
        x.data_ptr(),
        w.data_ptr(),
        _p(bias),
        y.data_ptr(),
        n,
        h,
        wd,
        c,
        k,
        gw,
        r,
        s,
        stride[0],
        stride[1],
        pad[0],
        pad[1],
        act,
        ldy,
        cfg,
        current_stream(),
    )
    _check(rc, "fvm_r3 gconv2")
    return y


def halo3(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    res: torch.Tensor | None,
    act: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """3x3 stride-1 conv, C = K in (32, 48), on halo_conv (gated) where the map is big enough for it to win."""
    from fastforks.kernels import halo_conv  # noqa: PLC0415 - a gated library: loaded by the models that opt in

    if act <= halo_conv.MAX_ACT and halo_conv.supported(x, w, (1, 1), (1, 1)):
        return halo_conv.conv3(x, w, bias, res, act, out)
    return conv_fused(x, w, bias, res, (1, 1), (1, 1), act, out=out)


def se_scale(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """X * sigmoid(s) with s `[N, C, 1, 1]` (squeeze-excite gate)."""
    if x.dim() != 4 or x.shape[1] % 8 or x.dtype != _HALF or s.shape != (*x.shape[:2], 1, 1):  # noqa: PLR2004
        return x * torch.sigmoid(s)
    n, c, h, w = x.shape
    x = x.contiguous(memory_format=_CL)
    s = s.reshape(n, c).contiguous()
    y = torch.empty_like(x, memory_format=_CL)
    rc = _lib("r3", x).se_scale(x.data_ptr(), s.data_ptr(), y.data_ptr(), n, h * w, c, current_stream())
    _check(rc, "fvm_r3 se_scale")
    return y


def stem_pool(
    x: torch.Tensor,
    w_t: torch.Tensor,
    bias: torch.Tensor | None,
    stride: Sequence[int],
    pad: Sequence[int],
    act: int,
    pk: int,
    ps: int,
    pp: int,
    ceil: bool,  # noqa: FBT001
) -> torch.Tensor:
    """Stem conv + act + max pool in one kernel, from the raw fp32 / fp16 NCHW input (C <= 4); w_t `[R, S, C, K]`."""
    need_act("stem_pool", act, HARDSWISH)
    x = x.contiguous()
    n, c, h, w = x.shape
    r, s, _, k = w_t.shape
    if w_t.shape[2] != c or c > 4 or not w_t.is_contiguous() or w_t.dtype != _HALF:  # noqa: PLR2004
        msg = "stem_pool: weight [R, S, C <= 4, K] contiguous fp16"
        raise ValueError(msg)
    p, q = (h + 2 * pad[0] - r) // stride[0] + 1, (w + 2 * pad[1] - s) // stride[1] + 1
    p2, q2 = _osz(p, pk, ps, pp, ceil=ceil), _osz(q, pk, ps, pp, ceil=ceil)
    y = _empty(n, k, p2, q2, x)
    rc = _lib("r3", x).stem_pool(
        x.data_ptr(), int(x.dtype == torch.float32), w_t.data_ptr(), _p(bias), y.data_ptr(), n, c, h, w, k, r, s,
        stride[0], stride[1], pad[0], pad[1], act, pk, ps, pp, p2, q2, current_stream(),
    )  # fmt: skip
    _check(rc, f"fvm_r3 stem_pool (K {k})")
    return y


def cat2(
    x: torch.Tensor,
    wm: torch.Tensor,
    bm: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w3: torch.Tensor,
    b3: torch.Tensor | None,
    act: int,
    mmax: int,
) -> torch.Tensor:
    """cat([act(conv1x1(x)), act(convKxK(x))], 1) as one merged or two buffer-sharing convs.

    One merged KxK conv (`wm`, 1x1 zero-padded) up to `mmax` output pixels, else both convs into one buffer.
    """
    m = x.shape[0] * x.shape[2] * x.shape[3]
    r = w3.shape[2]
    pd, one = (r // 2, r // 2), (1, 1)
    if m <= mmax:
        return conv_fused(x, wm, bm, None, pd, one, act)
    k1, k3 = w1.shape[0], w3.shape[0]
    y = _empty(x.shape[0], k1 + k3, x.shape[2], x.shape[3], x)
    conv_fused(x, w1, b1, None, (0, 0), one, act, out=y.narrow(1, 0, k1))
    conv_fused(x, w3, b3, None, pd, one, act, out=y.narrow(1, k1, k3))
    return y


# --- fvm_mb -----------------------------------------------------------------------------------------------------


def stem_direct(
    x: torch.Tensor, w_t: torch.Tensor, bias: torch.Tensor | None, stride: Sequence[int], pad: Sequence[int], act: int
) -> torch.Tensor:
    """Stem conv straight from the raw fp32 / fp16 NCHW input (C <= 4); w_t `[R, S, C, K]`, K in `STEM_K`."""
    need_act("stem_direct", act, GELU_TANH)
    x = x.contiguous()
    n, c, h, w = x.shape
    r, s, _, k = w_t.shape
    if w_t.shape[2] != c or c > 4 or not w_t.is_contiguous() or w_t.dtype != _HALF:  # noqa: PLR2004
        msg = "stem_direct: weight [R, S, C <= 4, K] contiguous fp16"
        raise ValueError(msg)
    p, q = (h + 2 * pad[0] - r) // stride[0] + 1, (w + 2 * pad[1] - s) // stride[1] + 1
    y = _empty(n, k, p, q, x)
    rc = _lib("mb", x).stem_direct(
        x.data_ptr(), int(x.dtype == torch.float32), w_t.data_ptr(), _p(bias), y.data_ptr(), n, c, h, w, k, r, s,
        stride[0], stride[1], pad[0], pad[1], act, current_stream(),
    )  # fmt: skip
    _check(rc, f"fvm_mb stem_direct (K {k})")
    return y


def linattn2(xa: torch.Tensor, xb: torch.Tensor, eps: float) -> torch.Tensor:
    """EfficientViT ReLU linear attention (head dim 32) over the heads of xa `[B, HA*96, H, W]` then xb."""
    ok = (
        xa.dtype == _HALF
        and xa.is_contiguous(memory_format=_CL)
        and xa.shape[1] % 96 == 0
        and xb.is_contiguous(memory_format=_CL)
        and xb.shape[1] % 96 == 0
        and xa.shape[2:] == xb.shape[2:]
    )
    if not ok:
        msg = "linattn2: fp16 channels-last [B, heads*96, H, W] x2"
        raise ValueError(msg)
    b, _, h, w = xa.shape
    ha, hb = xa.shape[1] // 96, xb.shape[1] // 96
    y = _empty(b, (ha + hb) * 32, h, w, xa)
    rc = _lib("mb", xa).linattn2(xa.data_ptr(), xb.data_ptr(), y.data_ptr(), b, h * w, ha, hb, eps, current_stream())
    _check(rc, "fvm_mb linattn2")
    return y


def chan_gather(x: torch.Tensor, out: torch.Tensor, gsrc: torch.Tensor, gdst: torch.Tensor) -> torch.Tensor:
    """out[p, gdst[b] + k] = x[p, gsrc[8 b + k]] (-1: 0) for every pixel; returns `out`."""
    ok = (
        x.is_contiguous(memory_format=_CL)
        and out.is_contiguous(memory_format=_CL)
        and x.shape[0] == out.shape[0]
        and x.shape[2:] == out.shape[2:]
        and gsrc.numel() == 8 * gdst.numel()
    )
    if not ok:
        msg = "chan_gather: channels-last x / out of the same size, 8 sources per destination block"
        raise ValueError(msg)
    npix = x.shape[0] * x.shape[2] * x.shape[3]
    rc = _lib("mb", x).chan_gather(
        x.data_ptr(),
        out.data_ptr(),
        gsrc.data_ptr(),
        gdst.data_ptr(),
        npix,
        gdst.numel(),
        x.shape[1],
        out.shape[1],
        current_stream(),
    )
    _check(rc, "fvm_mb chan_gather")
    return out


def dwmult(
    x: torch.Tensor, w_rsk: torch.Tensor, bias: torch.Tensor | None, stride: Sequence[int], pad: Sequence[int], act: int
) -> torch.Tensor:
    """Depthwise conv with a channel multiplier (K = C * mult); w_rsk `[R, S, K]`."""
    need_act("dwmult", act, GELU_TANH)
    x = x.contiguous(memory_format=_CL)
    n, c, h, w = x.shape
    r, s, k = w_rsk.shape
    if k % c or k % 8 or x.dtype != _HALF:
        msg = "dwmult: K % C == 0, K % 8 == 0, fp16"
        raise ValueError(msg)
    p, q = (h + 2 * pad[0] - r) // stride[0] + 1, (w + 2 * pad[1] - s) // stride[1] + 1
    y = _empty(n, k, p, q, x)
    rc = _lib("mb", x).dwmult(
        x.data_ptr(),
        w_rsk.data_ptr(),
        _p(bias),
        y.data_ptr(),
        n,
        h,
        w,
        c,
        k,
        r,
        s,
        stride[0],
        stride[1],
        pad[0],
        pad[1],
        act,
        current_stream(),
    )
    _check(rc, "fvm_mb dwmult")
    return y


# --- fvm_extra --------------------------------------------------------------------------------------------------


def rope_qk(qkv: torch.Tensor, emb: torch.Tensor, npt: int, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Qkv `[B, N, 3*H*D]` -> q, k `[B, N, H, D]` with the rotary embedding applied.

    `emb` `[N - npt, 2*D]` (timm interleaved pairs) on all but the first `npt` tokens.
    """
    if not qkv.is_contiguous() or qkv.dtype != _HALF:
        msg = "rope_qk: contiguous fp16 qkv"
        raise ValueError(msg)
    b, n, c3 = qkv.shape
    d = c3 // 3 // heads
    e = emb.to(torch.float32).contiguous()
    if tuple(e.shape) != (n - npt, 2 * d):
        msg = f"rope_qk: emb shape {tuple(e.shape)} vs N - npt = {n - npt}"
        raise ValueError(msg)
    q = torch.empty((b, n, heads, d), dtype=_HALF, device=qkv.device)
    k = torch.empty_like(q)
    rc = _lib("extra", qkv).rope_qk(
        qkv.data_ptr(), e.data_ptr(), q.data_ptr(), k.data_ptr(), b, n, heads, d, npt, current_stream()
    )
    _check(rc, "fvm_extra rope_qk")
    return q, k


def swiglu_ln(gx: torch.Tensor, w: torch.Tensor, b: torch.Tensor, hid: int, eps: float) -> torch.Tensor:
    """Gx `[..., 2*Hp]` = [gate | x] -> LayerNorm(silu(gate) * x) over the first `hid` channels, `[..., Hp]`."""
    if not gx.is_contiguous() or gx.dtype != _HALF:
        msg = "swiglu_ln: contiguous fp16"
        raise ValueError(msg)
    hp = gx.shape[-1] // 2
    m = gx.numel() // gx.shape[-1]
    y = torch.empty((*gx.shape[:-1], hp), dtype=_HALF, device=gx.device)
    rc = _lib("extra", gx).swiglu_ln(
        gx.data_ptr(), w.data_ptr(), b.data_ptr(), y.data_ptr(), m, hid, hp, eps, current_stream()
    )
    _check(rc, "fvm_extra swiglu_ln")
    return y
