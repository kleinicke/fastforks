"""Depthwise convolution over channels-last fp16 with the taps unrolled: same bits as `conv_ops.dwconv` (fvm_conv).

fvm_conv's `dwconv_tw` loops the taps at run time and is latency bound on small maps (D-FINE-N's 5 x 5 convs on 40 x 40
and 20 x 20: ~9.5 us each). Here every R x S tap is unrolled (R = S in 3, 5, 7; stride 1 or 2), so the loads of all
taps are in flight together, and a thread covers 2, 4 or 8 channels (more threads on small maps). `out` writes into a
channel slice of a wider channels-last tensor; `shift` adds a scalar after the activation as a separate fp16 add would.
`dw7_layer_norm`: ConvNeXt's 7 x 7 depthwise conv + LayerNorm in one launch (the ConvNeXt widths, `LN_CHANNELS`).
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

_KS, _STRIDES, _VECS, _TWS = (3, 5, 7), (1, 2), (2, 4, 8), (1, 2)
TILE_KS = (5, 7, 15)  # the `dws` kernel sizes (stride-1 depthwise convs from a shared-memory tile)
# `dwconv` runs its stride-1 5 x 5 / 7 x 7 convs as `dws` on integrated GPUs (Orin: 1.1-1.8x at every map size measured,
# bit-identical: the same tap order; 3 x 3 was slower at large maps). Other GPUs: not measured, `dw` as before.
_TILE_ROUTED = (5, 7)
_TILE_OH, _TILE_OW = 8, 32  # fixed: DWS_OH, DWS_OW in dw_conv.cu
_LN_TX = 4  # fixed: LN_TX in dw_conv.cu; at most 1536 // C rows (192 threads) per block
LN_CHANNELS = (96, 128, 192, 256, 384, 512, 768, 1024, 1536)  # the widths with a `dw7_layer_norm` kernel
SIGNATURES = (
    {f"dw_k{k}_s{s}_v{v}_t{t}": "ppppiiiiiiiiiiifi" for k in _KS for s in _STRIDES for v in _VECS for t in _TWS}
    | {f"dw7_ln_c{c}": "pippppfpii" for c in LN_CHANNELS}
    | {f"dws_k{k}": "ppppiiiiiiiiii" for k in TILE_KS}
)
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


@functools.cache
def _sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _pixel_ld(t: torch.Tensor) -> int:
    """Pixel stride of a channels-last `[N, C, H, W]` view with evenly spaced pixels (e.g. a channel slice), else 0.

    Size-1 dims may carry any stride (PyTorch keeps NCHW strides on 1x1 maps) and are skipped (`conv_ops._pixel_ld`).
    """
    n, c, h, w = t.shape
    s0, s1, s2, s3 = t.stride()
    ld = s3 if w > 1 else s2 if h > 1 else s0 if n > 1 else -(-c // 8) * 8
    ok = ld >= c and (c == 1 or s1 == 1) and (h == 1 or s2 == w * ld) and (n == 1 or s0 == h * w * ld)
    return ld if ok else 0


def supported(x: torch.Tensor, weight: torch.Tensor, stride: tuple[int, int], padding: tuple[int, int]) -> bool:
    """Whether `dwconv` takes this depthwise conv (`weight` `[R, S, C]`)."""
    r, s, c = weight.shape
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and x.ndim == 4  # noqa: PLR2004
        and x.shape[1] == c
        and c % 2 == 0
        and x.data_ptr() % 4 == 0
        and (ld := _pixel_ld(x)) > 0
        and ld % 2 == 0
        and r == s
        and r in _KS
        and stride[0] == stride[1]
        and stride[0] in _STRIDES
        and padding[0] == padding[1]
        and weight.is_contiguous()
        and weight.dtype == x.dtype
    )


def dwconv(  # noqa: PLR0913, PLR0917 - a convolution's arguments
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: tuple[int, int],
    padding: tuple[int, int],
    act: int = 0,
    shift: float | None = None,
    out: torch.Tensor | None = None,
    vec: int | None = None,
    tw: int | None = None,
) -> torch.Tensor:
    """`act(conv(x)) [+ shift]` for a `supported` depthwise conv: channels-last fp16 `[N, C, P, Q]` (or `out`)."""
    r, _, c = weight.shape
    n, _, h, w = x.shape
    st, pad = stride[0], padding[0]
    if (
        r in _TILE_ROUTED
        and st == 1
        and pad == r // 2
        and shift is None
        and vec is None
        and tw is None
        and _integrated(x.device)
        and has_tile(x.device, r)
        and _tile_args_ok(x, weight, bias, out)
    ):
        return dwconv_tile(x, weight, bias, act, out=out)
    p, q = (h + 2 * pad - r) // st + 1, (w + 2 * pad - r) // st + 1
    if out is None:
        out = torch.empty((n, c, p, q), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    ldx, ldy = _pixel_ld(x), _pixel_ld(out)
    if not (ldx and ldy and out.shape == (n, c, p, q) and out.dtype == x.dtype):
        msg = f"dw_conv: x and out ({(n, c, p, q)}) must be channels-last fp16 (channel slices allowed)"
        raise ValueError(msg)
    ptrs = (x.data_ptr() // 2, out.data_ptr() // 2, c, ldx, ldy)  # in fp16 elements
    fits = [v for v in _VECS if all(a % v == 0 for a in ptrs)]
    if vec is None:  # RTX 5060 Ti (36 SMs), D-FINE's maps (results/kgap_trt/dfine_bb): ~8k threads, else narrower
        elems = n * p * q * c
        vec = max(fits, default=0)
        while vec > 2 and elems // vec < 8192:  # noqa: PLR2004
            vec //= 2
        tw = tw or (2 if vec == 8 and elems // 16 >= 12288 else 1)  # noqa: PLR2004 - 2 columns once that keeps ~12k
    if vec not in fits or x.data_ptr() % 2 or out.data_ptr() % 2:
        msg = "dw_conv: x / out pointers, channels and pixel strides must be multiples of 2 fp16 elements"
        raise ValueError(msg)
    tw = tw or 1
    threads = n * p * (-(-q // tw)) * (c // vec)
    if threads:
        load(x.device).launch(
            f"dw_k{r}_s{st}_v{vec}_t{tw}",
            (-(-threads // 128), 1, 1),
            (128, 1, 1),
            x,
            weight,
            bias,
            out,
            n,
            h,
            w,
            c // vec,
            p,
            q,
            pad,
            pad,
            ldx,
            ldy,
            act,
            0.0 if shift is None else shift,
            int(shift is not None),
        )
    return out


def has_tile(device: torch.device, k: int) -> bool:
    """Whether this build has `dwconv_tile` for `k x k` taps (builds before it do not list it)."""
    return k in TILE_KS and f"dws_k{k}" in load(device).symbols


@functools.cache
def _integrated(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_properties(device).is_integrated


def _tile_args_ok(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor | None) -> bool:
    """Whether `dwconv_tile` takes these operands (its `ValueError` conditions, false instead)."""
    r, s, c = weight.shape
    ld, ldy = _pixel_ld(x), (c if out is None else _pixel_ld(out))
    return (
        r == s
        and r in TILE_KS
        and x.dtype == weight.dtype == torch.float16
        and x.shape[1] == c
        and c % 4 == 0
        and ld > 0
        and ld % 4 == 0
        and x.data_ptr() % 8 == 0
        and ldy > 0
        and ldy % 4 == 0
        and (out is None or (out.shape == x.shape and out.dtype == x.dtype and out.data_ptr() % 8 == 0))
        and (bias is None or (bias.dtype == torch.float16 and bias.numel() == c))
    )


def dwconv_tile(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, act: int = 0, out: torch.Tensor | None = None
) -> torch.Tensor:
    """`act(conv(x))` for a stride-1 `k x k` depthwise conv with zero padding `k // 2` (`k` in `TILE_KS`).

    From shared-memory tiles of 16 channels x 8 x 32 outputs: Orin, 256 x 15 x 15 at 135 x 240, 5.0 ms against
    11.9 ms for the FFT conv with its residual and GELU. `x` channels-last fp16 `[N, C, H, W]` (channel slices
    allowed), `C % 4 == 0`; `weight` fp16 `[k, k, C]`; returns channels-last `[N, C, H, W]` (or writes `out`, a
    channels-last view such as a channel slice).

    Raises:
        ValueError: The layout, dtype or sizes are not supported.
    """
    r, _, c = weight.shape
    n, _, h, w = x.shape
    if not _tile_args_ok(x, weight, bias, out):
        msg = f"dwconv_tile: x {tuple(x.shape)} {x.dtype} (pixel stride {_pixel_ld(x)}), weight {tuple(weight.shape)}"
        raise ValueError(msg)
    if out is None:
        out = torch.empty((n, c, h, w), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    if out.numel():
        grid = (-(-w // _TILE_OW), -(-h // _TILE_OH), n * -(-c // 16))
        p = r // 2
        load(x.device).launch(
            f"dws_k{r}",
            grid,
            (128, 1, 1),
            x,
            weight.contiguous(),
            bias,
            out,
            h,
            w,
            c,
            h,
            w,
            p,
            p,
            _pixel_ld(x),
            _pixel_ld(out),
            act,
        )
    return out


def dw7_layer_norm(  # noqa: PLR0913, PLR0917 - the conv's and the norm's parameters
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """`layer_norm(conv(x))` over channels for a 7 x 7 depthwise conv (stride 1, padding 3), C in `LN_CHANNELS`.

    One launch: the conv (the bits of `dwconv`), rounded to fp16, then the LayerNorm in fp32. `x`: channels-last fp16
    `[N, C, H, W]` (a channel slice of a wider tensor is fine); `weight` `[7, 7, C]`, the rest `[C]`, fp16.
    Returns packed fp16 `[N, H, W, C]`.
    """
    n, c, h, w = x.shape
    ld = _pixel_ld(x)
    params = (bias, ln_weight, ln_bias)
    if not (
        c in LN_CHANNELS
        and x.is_cuda
        and x.dtype == torch.float16
        and ld > 0
        and ld % 8 == 0
        and x.data_ptr() % 16 == 0
        and weight.shape == (7, 7, c)
        and all(t.dtype == torch.float16 and t.is_contiguous() for t in (weight, *params))
        and all(t.shape == (c,) for t in params)
        and n <= 65535  # noqa: PLR2004 - grid y
    ):
        msg = f"dw7_layer_norm: channels-last fp16 x [N, C in {LN_CHANNELS}, H, W] (16-byte pixels), weight [7, 7, C]"
        raise ValueError(msg)
    y = torch.empty((n, h, w, c), dtype=x.dtype, device=x.device)
    # the most rows per block that still give every SM a block (results/kgap_trt/cnx_dwln/sweep3.log)
    segs, rows, sms = h * -(-w // _LN_TX), 1536 // c, _sms(x.device)
    while rows > 1 and -(-segs // rows) * n < sms:
        rows //= 2
    if n and segs:
        load(x.device).launch(
            f"dw7_ln_c{c}", (-(-segs // rows), n, 1), (c // 8, rows, 1), x, ld, weight, bias, ln_weight, ln_bias,
            float(eps), y, h, w,
        )  # fmt: skip
    return y
