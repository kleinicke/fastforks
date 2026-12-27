"""3 x 3 stride-1 convs with 32 or 48 channels on halo tiles, and HRNet's fuse-layer sums (`halo_conv.cu`).

A persistent block keeps the weights in shared memory and stages each 16 x 24 output tile with its halo once, so the
input is not re-read per tap as in the implicit-GEMM convs: 5 .. 27 % faster than those on big maps, slower on small
ones (`supported`). `pre` (C = 48) applies InstanceNorm + SiLU to the input tile in shared memory first, with the bits
of `group_silu.group_silu` (unit weight, zero bias), so the normalized map is never written out.
`up_add` runs HRNet's fuse-layer sums (nearest-upsampled terms, then ReLU) in one pass with the bits of the chain.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, shared_memory
from fastforks.kernels._gemm import pixel_stride

SHAPES = ((32, 32), (48, 48))  # (C, K) instances
PRE_CHANNELS = 48  # the one `pre` (InstanceNorm + SiLU) instance
MAX_ACT = 6  # the activation codes it knows, those of `conv_ops` up to this one
_MIN_PIXELS = 650  # output pixels per SM from which it beats the implicit-GEMM conv (RTX 5060 Ti: 23400)
_ROWS, _COLS, _THREADS = 16, 24, 384  # output tile and threads of a block
SIGNATURES = dict.fromkeys(("halo3_c32", "halo3_c48", "halo3_c48_norm"), "pippippiiiiip")
UP_TERMS = 4  # up_add: at most this many added terms
SIGNATURES["up_add"] = "pipi" + "pii" * UP_TERMS + "iiiii"
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


@functools.cache
def _device(index: int) -> tuple[int, int]:
    """SM count and shared memory per SM of a CUDA device."""
    p = torch.cuda.get_device_properties(index)
    return p.multi_processor_count, getattr(p, "shared_memory_per_multiprocessor", 100 * 1024)


def _smem(c: int, k: int) -> int:
    return c // 16 * 32 * (9 * k + (_ROWS + 2) * (_COLS + 2))  # weights and the tile with its halo


def supported(x: torch.Tensor, w: torch.Tensor, stride: tuple[int, int], padding: tuple[int, int]) -> bool:
    """Whether `conv3` takes this conv (weight `[K, C, 3, 3]` channels-last fp16) and is the fastest one for it."""
    k, c, r, s = w.shape
    return (
        not torch.version.hip  # HRNet-W32 on an RX 7900 XTX: 101 ms with it (it runs out of registers), 10 without
        and (c, k) in SHAPES
        and (r, s) == (3, 3)
        and tuple(stride) == (1, 1)
        and tuple(padding) == (1, 1)
        and x.is_cuda
        and x.dtype == torch.float16
        and w.dtype == torch.float16
        and x.ndim == 4  # noqa: PLR2004
        and x.shape[1] == c
        and x.shape[3] > 1
        and _smem(c, k) <= shared_memory(x.device)
        and x.numel() // c >= _MIN_PIXELS * _device(x.get_device())[0]
        and w.is_contiguous(memory_format=torch.channels_last)
    )


def conv3(  # noqa: PLR0913, PLR0917 - a fused convolution's arguments
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    res: torch.Tensor | None,
    act: int,
    out: torch.Tensor | None = None,
    pre: torch.Tensor | None = None,
) -> torch.Tensor:
    """`act(conv(x, w) + bias (+ res))`: channels-last fp16 `[N, K, H, W]` (or into `out`), `bias` fp16 or float32.

    `pre`, float32 `[N * C, 2]` (mean, rstd) from `group_silu.group_stats(x, C, eps)`, convolves
    `silu((x - mean) * rstd)` instead of `x` (C = 48).
    """
    k, c = w.shape[:2]
    n, _, h, wd = x.shape
    if (ldx := pixel_stride(x)) == 0 or ldx % 8 or x.data_ptr() % 16:
        x = x.contiguous(memory_format=torch.channels_last)
        ldx = c
    if out is None:
        out = torch.empty((n, k, h, wd), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    ldy = pixel_stride(out)
    if res is not None:
        res = res.contiguous(memory_format=torch.channels_last)
    bad_res = res is not None and res.shape != out.shape
    bad_pre = pre is not None and (
        c != PRE_CHANNELS or pre.dtype != torch.float32 or pre.shape != (n * c, 2) or not pre.is_contiguous()
    )
    if not (ldy and ldy % 2 == 0 and out.shape == (n, k, h, wd)) or bad_res or bad_pre or act > MAX_ACT:
        msg = (
            f"halo_conv: out must be channels-last [N, K, H, W], a residual of the same shape, act <= {MAX_ACT}; pre"
            " needs C = 48 and float32 [N * C, 2] statistics"
        )
        raise ValueError(msg)
    tiles = n * -(-h // _ROWS) * -(-wd // _COLS)
    if not tiles:
        return out
    sms, per_sm = _device(x.device.index)
    smem = _smem(c, k)
    grid = min(tiles, sms * max(1, min(4, per_sm // (smem + 1024))))
    name = f"halo3_c{c}" + ("_norm" if pre is not None else "")
    fb = int(bias is not None and bias.dtype == torch.float32)
    args = (x, ldx, w, bias, fb, res, out, ldy, n, h, wd, act, pre)
    load(x.device).launch(name, (grid, 1, 1), (_THREADS, 1, 1), *args, smem=smem)
    return out


def up_add_supported(a: torch.Tensor, terms: tuple[torch.Tensor, ...], scales: tuple[int, ...]) -> bool:
    """Whether `up_add` takes `a + up(t0, s0) + ...`: channels-last fp16 CUDA maps, C % 8 == 0, exact multiples."""
    if not (a.is_cuda and a.dtype == torch.float16 and a.ndim == 4 and 0 < len(terms) <= UP_TERMS):  # noqa: PLR2004
        return False
    n, c, h, w = a.shape
    if c % 8 or w < 2 or n * h > 65535 or n * h * w == 0:  # noqa: PLR2004 - grid.y limit
        return False
    for t, s in zip((a, *terms), (1, *scales), strict=True):
        ld = pixel_stride(t)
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
            slots += [t, pixel_stride(t), scales[k]]
        else:
            slots += [None, 0, 1]
    grid = (-(-(w * c // 8) // 256), n * h, 1)
    args = (out, c, a, pixel_stride(a), *slots, len(terms), h, w, c, int(relu))
    load(a.device).launch("up_add", grid, (256, 1, 1), *args)
    return out
