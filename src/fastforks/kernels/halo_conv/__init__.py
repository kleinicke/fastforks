"""3 x 3 stride-1 convs with 32 .. 64 channels on halo tiles: the bits of fvm_conv's `conv_fused` or fvm_r3's `gconv2`.

A persistent CTA keeps the weights in shared memory and stages each 16 x 8 output tile with its halo once, so the input
is not re-read per tap and the MMA tile is as wide as K (the implicit-GEMM convs use 64 .. 128-channel tiles). Every
output has the MMA chain of the conv it replaces: `order=0` conv_fused (32-channel blocks, then taps; float epilogue
with an optional residual), `order=1` gconv2 (taps, then 16-channel blocks; half2 bias add, no residual).
`pre` (C = 48, order 0) applies InstanceNorm + SiLU to the input tile in shared memory first, with the bits of
`group_silu.group_silu` (unit weight, zero bias), so the normalized map is never written out.
`up_add` runs HRNet's fuse-layer sums (nearest-upsampled terms, then ReLU) in one pass with the bits of the chain.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SHAPES = ((32, 32), (48, 48))  # (C, K) instances
PRE_CHANNELS = 48  # the one `pre` (InstanceNorm + SiLU) instance
_TILES = ((4, 3),)  # warps (WY, WX): output tile 4 WY x 8 WX
_KERNELS = [f"halo3_c{c}_k{c}_o{o}_w{wy}x{wx}" for c in (32, 48) for o in (0, 1) for wy, wx in _TILES]
_KERNELS.append("halo3_c48_k48_o0_w4x3_n")  # + InstanceNorm + SiLU on the input
SIGNATURES = dict.fromkeys(_KERNELS, "pippippiiiiip")
UP_TERMS = 4  # up_add: at most this many added terms
SIGNATURES["up_add"] = "pipi" + "pii" * UP_TERMS + "iiiii"
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


@functools.cache
def _device(index: int) -> tuple[int, int]:
    """SM count and shared memory per SM of a CUDA device."""
    p = torch.cuda.get_device_properties(index)
    return p.multi_processor_count, getattr(p, "shared_memory_per_multiprocessor", 100 * 1024)


def _pixel_ld(t: torch.Tensor) -> int:
    """Pixel stride of a channels-last `[N, C, H, W]` map with evenly spaced pixels (a channel slice is OK), else 0."""
    n, c, h, w = t.shape
    s0, s1, s2, s3 = t.stride()
    ok = (c == 1 or s1 == 1) and (w == 1 or s3 >= c) and (h == 1 or s2 == w * s3) and (n == 1 or s0 == h * w * s3)
    return s3 if ok and w > 1 else 0


def supported(x: torch.Tensor, w: torch.Tensor, stride: tuple[int, int], padding: tuple[int, int]) -> bool:
    """Whether `conv3` takes this conv (weight `[K, C, 3, 3]` channels-last fp16)."""
    k, c, r, s = w.shape
    return (
        (c, k) in SHAPES
        and (r, s) == (3, 3)
        and tuple(stride) == (1, 1)
        and tuple(padding) == (1, 1)
        and x.is_cuda
        and x.dtype == torch.float16
        and w.dtype == torch.float16
        and x.ndim == 4  # noqa: PLR2004
        and x.shape[1] == c
        and x.shape[3] > 1
        and w.is_contiguous(memory_format=torch.channels_last)
    )


def conv3(  # noqa: PLR0913, PLR0917 - a fused convolution's arguments
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    res: torch.Tensor | None,
    act: int,
    order: int,
    out: torch.Tensor | None = None,
    ctas: int | None = None,
    warps: tuple[int, int] = (4, 3),
    pre: torch.Tensor | None = None,
) -> torch.Tensor:
    """`act(conv(x, w) + bias (+ res))` for a `supported` conv: channels-last fp16 `[N, K, H, W]` (or into `out`).

    `order` 0: the bits of `conv_fused` (residual allowed), 1: those of `gconv2` (no residual). A float32 `bias`
    (order 0 only) makes the epilogue that of cutlass_conv's affine mode (`cnn_kernels.conv_fused`). `pre`, float32
    `[N * C, 2]` (mean, rstd) from `group_silu.group_stats(x, C, eps)`, convolves `silu((x - mean) * rstd)` instead
    of `x` (C = 48, order 0, default warps).
    """
    k, c = w.shape[:2]
    n, _, h, wd = x.shape
    if (ldx := _pixel_ld(x)) == 0 or ldx % 8 or x.data_ptr() % 16:
        x = x.contiguous(memory_format=torch.channels_last)
        ldx = c
    if out is None:
        out = torch.empty((n, k, h, wd), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    ldy = _pixel_ld(out)
    if res is not None:
        res = res.contiguous(memory_format=torch.channels_last)
    bad_res = res is not None and (order or res.shape != out.shape)
    fb = int(bias is not None and bias.dtype == torch.float32)
    bad_pre = pre is not None and (
        order
        or (c, warps) != (PRE_CHANNELS, (4, 3))
        or pre.dtype != torch.float32
        or pre.shape != (n * c, 2)
        or not pre.is_contiguous()
    )
    if not (ldy and ldy % 2 == 0 and out.shape == (n, k, h, wd)) or bad_res or (fb and order) or bad_pre:
        msg = (
            "halo_conv: out must be channels-last [N, K, H, W]; a residual or a float32 bias needs order 0 (a residual"
            " also the output's shape); pre needs C = 48, order 0, warps (4, 3) and float32 [N * C, 2] statistics"
        )
        raise ValueError(msg)
    th, tw = 4 * warps[0], 8 * warps[1]
    tiles = n * -(-h // th) * -(-wd // tw)
    if not tiles:
        return out
    sms, per_sm = _device(x.device.index)
    wbytes, xbytes = c // 16 * 9 * k * 32, c // 16 * (th + 2) * (tw + 2) * 32
    smem = wbytes + xbytes
    grid = ctas or min(tiles, sms * max(1, min(4, per_sm // (smem + 1024))))
    name = f"halo3_c{c}_k{k}_o{order}_w{warps[0]}x{warps[1]}" + ("_n" if pre is not None else "")
    args = (x, ldx, w, bias, fb, res, out, ldy, n, h, wd, act, pre)
    load(x.device).launch(name, (grid, 1, 1), (32 * warps[0] * warps[1], 1, 1), *args, smem=smem)
    return out


def up_add_supported(a: torch.Tensor, terms: tuple[torch.Tensor, ...], scales: tuple[int, ...]) -> bool:
    """Whether `up_add` takes `a + up(t0, s0) + ...`: channels-last fp16 CUDA maps, C % 8 == 0, exact multiples."""
    if not (a.is_cuda and a.dtype == torch.float16 and a.ndim == 4 and 0 < len(terms) <= UP_TERMS):  # noqa: PLR2004
        return False
    n, c, h, w = a.shape
    if c % 8 or w < 2 or n * h > 65535 or n * h * w == 0:  # noqa: PLR2004 - grid.y limit
        return False
    for t, s in zip((a, *terms), (1, *scales), strict=True):
        ld = _pixel_ld(t) if t.shape[3] > 1 else (c if t.is_contiguous(memory_format=torch.channels_last) else 0)
        if (
            t.dtype != torch.float16
            or t.device != a.device
            or h % s
            or w % s
            or t.shape != (n, c, h // s, w // s)
            or ld == 0
            or ld % 8
            or t.data_ptr() % 16
        ):
            return False
    return True


def up_add(a: torch.Tensor, terms: tuple[torch.Tensor, ...], scales: tuple[int, ...], relu: bool) -> torch.Tensor:  # noqa: FBT001
    """`relu?(((a + up(t0, s0)) + up(t1, s1)) ...)`: nearest upsampling, each add rounded to fp16 in turn.

    For `up_add_supported` inputs; returns a new channels-last `[N, C, H, W]` map.
    """
    n, c, h, w = a.shape
    out = torch.empty_like(a, memory_format=torch.channels_last)
    slots: list[torch.Tensor | int | None] = []
    for k in range(UP_TERMS):
        if k < len(terms):
            t = terms[k]
            slots += [t, _pixel_ld(t) if t.shape[3] > 1 else c, scales[k]]
        else:
            slots += [None, 0, 1]
    grid = (-(-(w * c // 8) // 256), n * h, 1)
    args = (out, c, a, _pixel_ld(a), *slots, len(terms), h, w, c, int(relu))
    load(a.device).launch("up_add", grid, (256, 1, 1), *args)
    return out
