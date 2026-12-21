"""Fused (modulated) deformable convolution: bilinear sampling + mask + conv + epilogue in one kernel.

`deform_conv.cu`. fp16 channels-last in / out, fp32 sampling and accumulation, no column buffer; the problem size
is a runtime argument (nothing is compiled or tuned per input size).
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fastforks._core.kernels import cubin_library

if TYPE_CHECKING:
    from fastforks._core.kernels import CubinModule

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernel in deform_conv.cu)
_ARGS = "pppppp" + "i" * 21 + "fi"
SIGNATURES = {
    "deform_conv_fwd": _ARGS,
    "deform_conv_fwd_n256": _ARGS,
    **{f"deform_conv_fwd_{v}": _ARGS for v in ("n32ft", "n64", "m64n64", "m32", "n256p")},
    "upsum_act": "ppppp" + "i" * 11 + "f",
}
TM, TN = 128, 128  # output pixels / channels per block (`_n256`, O > 128: 64 x 256, each pixel sampled once)
# Discrete GPUs, O <= 128: (kernel, pixels, channels per block, blocks resident per SM, time of one full wave of blocks
# relative to the 128 x 128 kernel's). Occupancy of the sm_120 build; wave times fitted on an RTX 5060 Ti sweep (the
# pipelined small tiles: within 1.2 % of the best tile per case).
_TILES = (
    ("deform_conv_fwd", TM, TN, 2, 1.0),
    ("deform_conv_fwd_m64n64", 64, 64, 4, 0.4),
    ("deform_conv_fwd_m32", 32, TN, 4, 0.53),
)
DG_MAX = 4
ACT_NONE, ACT_RELU = 0, 1

load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


@functools.cache
def _integrated(device: torch.device) -> bool:
    return bool(torch.cuda.get_device_properties(device).is_integrated)


@functools.cache
def _sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _variant(lib: CubinModule, device: torch.device, op: int, c: int, pixels: int) -> tuple[str, int, int]:
    """The kernel and its block tile (pixels, channels) for `op` padded output, `c` input channels, `pixels` outputs.

    All variants give the same bits; the choice is speed only.
    """
    if op > TN and "deform_conv_fwd_n256" in lib.symbols:  # builds before it: the 128 x 128 kernel
        piped = "deform_conv_fwd_n256p" in lib.symbols and not _integrated(device)  # measured on discrete GPUs only
        return "deform_conv_fwd_n256p" if piped else "deform_conv_fwd_n256", TM // 2, 2 * TN
    if _integrated(device):
        if "deform_conv_fwd_n64" in lib.symbols:  # narrow tiles, measured on the Orin only
            if op <= 32 and c <= 32:  # noqa: PLR2004 - the n32ft tile; FT pays off at a few vectors per pixel
                return "deform_conv_fwd_n32ft", TM, 32
            if op <= 64:  # noqa: PLR2004 - the n64 tile
                return "deform_conv_fwd_n64", TM, 64
    elif op > 16 and "deform_conv_fwd_m32" in lib.symbols:  # noqa: PLR2004 - 16 channels: too little work to gain
        return _fewest_waves(op, pixels, _sms(device))
    return "deform_conv_fwd", TM, TN


@functools.lru_cache(maxsize=1024)  # eager calls are host-bound: choose once per layer shape
def _fewest_waves(op: int, pixels: int, sms: int) -> tuple[str, int, int]:
    """The `_TILES` entry with the fewest waves of resident blocks, weighted by wave time (ties: 128 x 128)."""

    def waves(tile: tuple[str, int, int, int, float]) -> float:
        _, tm, tn, per_sm, wave = tile
        blocks = -(-pixels // tm) * -(-op // tn)
        return -(-blocks // (per_sm * sms)) * wave

    name, tm, tn, _, _ = min((tile for tile in _TILES if op <= tile[2]), key=waves)
    return name, tm, tn


def pack_weight(w: torch.Tensor) -> torch.Tensor:
    """`[O, C, kh, kw]` weights as the kernel's `[kh * kw * C, Op]` fp16 matrix (Op = O rounded up to 16)."""
    o, c, kh, kw = w.shape
    m = w.detach().permute(2, 3, 1, 0).reshape(kh * kw * c, o).half()
    op = -(-o // 16) * 16
    return torch.nn.functional.pad(m, (0, op - o)).contiguous()


def fit_reason(c: int, dg: int) -> str | None:
    """Why `c` input channels in `dg` deformable groups do not fit the kernel (None: they fit)."""
    if c % 16 or (c // dg) % 8 or c % dg or not 1 <= dg <= DG_MAX:
        return f"needs 16 | C, 8 | C / dg and dg <= {DG_MAX}; got C = {c}, dg = {dg}"
    return None


def _pixel_stride(t: torch.Tensor) -> int | None:
    """Pixel stride of a channels-last `[B, C, H, W]` tensor whose pixels are dense rows (channels may be padded)."""
    b, c, h, w = t.shape
    ps = t.stride(3)
    ok = t.stride(1) == 1 and ps >= c and t.stride(2) == w * ps and (b == 1 or t.stride(0) == h * w * ps)
    return ps if ok else None


def _shares_storage(out: torch.Tensor, *inputs: torch.Tensor | None) -> bool:
    ptr = out.untyped_storage().data_ptr()
    return any(v is not None and v.untyped_storage().data_ptr() == ptr for v in inputs)


def deform_conv(  # noqa: PLR0913, PLR0917 - conv geometry and epilogue
    x: torch.Tensor,
    om: torch.Tensor,
    w: torch.Tensor,
    out_channels: int,
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    deformable_groups: int,
    mask_scale: float | None,
    s: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
    act: int = ACT_NONE,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`act(deform_conv(x, offsets, mask) * s + t)` as a channels-last fp16 `[B, O, Ho, Wo]` tensor.

    `x`: channels-last fp16 `[B, C, H, W]`; `om`: the offset conv output, channels-last fp16 `[B, *, Ho, Wo]`:
    `dg * 2 * K` offsets ((dy, dx) per group and tap), then with `mask_scale` set `dg * K` mask logits (mask =
    `mask_scale * sigmoid(logit)`); `w` from `pack_weight`; `s` / `t` fp32 `[O]` or None, all on `x`'s device.
    Optional `out` may be a channel slice of a larger channels-last tensor. It must not share storage with inputs.
    Sample positions are clamped to [-2, H + 1] x [-2, W + 1] (zeros outside), so non-finite offsets give zeros.

    Raises:
        ValueError: The tensors do not have this layout, or the geometry does not fit the kernel (`fit_reason`).
    """
    b, c, h, wd = x.shape
    kh, kw = kernel_size
    k, dg = kh * kw, deformable_groups
    ho = (h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    wo = (wd + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    need = dg * (3 if mask_scale is not None else 2) * k
    xps, omps = _pixel_stride(x), _pixel_stride(om)
    op = -(-out_channels // 16) * 16
    if reason := fit_reason(c, dg):
        msg = f"deform_conv: {reason}"
        raise ValueError(msg)
    if (
        x.dtype != torch.float16
        or om.dtype != torch.float16
        or xps is None
        or xps % 8
        or x.data_ptr() % 16
        or omps is None
        or om.shape[0] != b
        or tuple(om.shape[2:]) != (ho, wo)
        or om.shape[1] < need
        or w.shape != (k * c, op)
        or w.dtype != torch.float16
        or not w.is_contiguous()
        or w.data_ptr() % 16
        or not all(
            v is None
            or (v.shape == (out_channels,) and v.dtype == torch.float32 and v.is_contiguous() and v.device == x.device)
            for v in (s, t)
        )
        or not x.device == om.device == w.device
    ):
        msg = (
            f"deform_conv: needs channels-last fp16 x / offsets and packed weights; got x {tuple(x.shape)} "
            f"{x.dtype}, offsets {tuple(om.shape)} {om.dtype} (need {need} channels at {ho} x {wo}), w {tuple(w.shape)}"
        )
        raise ValueError(msg)
    shape = (b, out_channels, ho, wo)
    if out is None:
        y = torch.empty(shape, device=x.device, dtype=torch.float16, memory_format=torch.channels_last)
        yps = out_channels
    else:
        yps = _pixel_stride(out) if out.shape == shape and out.layout == torch.strided else None
        if (
            yps is None
            or out.device != x.device
            or out.dtype != x.dtype
            or out.requires_grad
            or out.is_neg()
            or _shares_storage(out, x, om, w, s, t)
        ):
            msg = f"deform_conv: expected independent channels-last fp16 output of shape {shape}"
            raise ValueError(msg)
        y = out
    if y.numel():
        lib = load(x.device)
        name, tm, tn = _variant(lib, x.device, op, c, b * ho * wo)
        grid = (-(-b * ho * wo // tm), -(-op // tn), 1)
        lib.launch(
            name, grid, (256, 1, 1),
            x, om, w, s, t, y, b, h, wd, c, xps, ho, wo, omps, out_channels, op, yps,
            *stride, *padding, *dilation, kh, kw, dg,
            int(mask_scale is not None), float(mask_scale or 0.0), act,
        )  # fmt: skip
    return y


UPSUM_TERMS = 3
ACT_LEAKY = 2


def upsum_act(x: torch.Tensor, terms: list[torch.Tensor], act: int, slope: float = 0.0) -> torch.Tensor:
    """`act(x + up(t1) + up(t2) + ...)` in one pass: fp32 sums, one fp16 rounding.

    `up` is a bilinear resize to x's size (align_corners=False), exact for a term of x's size. fp16 channels-last
    `[N, C, H, W]` tensors with C % 8 == 0, at most `UPSUM_TERMS` terms of x's N and C. Raises ValueError otherwise
    (the caller checks `upsum_fits` first).
    """
    n, c, h, w = x.shape
    if not upsum_fits(x, terms):
        msg = f"upsum_act: needs fp16 channels-last [N, C % 8, H, W] and <= {UPSUM_TERMS} terms, got {x.shape} + "
        raise ValueError(msg + str([tuple(t.shape) for t in terms]))
    out = torch.empty_like(x, memory_format=torch.channels_last)
    sizes = [d for t in terms for d in t.shape[2:]] + [0, 0] * (UPSUM_TERMS - len(terms))
    ptrs = [*terms, *[None] * (UPSUM_TERMS - len(terms))]
    total = n * h * w * (c // 8)
    load(x.device).launch(
        "upsum_act", ((total + 255) // 256, 1, 1), (256, 1, 1), out, x, *ptrs, n, h, w, c, *sizes, act, slope
    )
    return out


def upsum_fits(x: torch.Tensor, terms: list[torch.Tensor]) -> bool:
    """Whether `upsum_act` takes `x` and `terms` (and this build has the kernel)."""
    return (
        "upsum_act" in load(x.device).symbols
        and len(terms) <= UPSUM_TERMS
        and x.dtype == torch.float16
        and x.dim() == 4  # noqa: PLR2004 - NCHW
        and x.shape[1] % 8 == 0
        and all(
            t.dtype == torch.float16
            and t.shape[:2] == x.shape[:2]
            and t.is_contiguous(memory_format=torch.channels_last)
            for t in terms
        )
        and x.is_contiguous(memory_format=torch.channels_last)
        and all(p.data_ptr() % 16 == 0 for p in (x, *terms))
    )
