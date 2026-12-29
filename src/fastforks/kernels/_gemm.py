"""Common host-side geometry checks and tile selection of the fused CUDA convs and GEMMs (`fused_conv.h`)."""

from __future__ import annotations

import functools
import inspect
import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.kernels import half_rate_fp32_acc

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

ACC32 = 64
"""Tile + `ACC32`: the same tile with fp32 accumulators, for cards that run them at full rate. Without it, for GeForce:
fp16 sums with their rounding errors added back (`Fp16Steps` in `fused_conv.h`)."""
EXACT = 128
"""Tile + `EXACT`: fp16 sums keep all their rounding errors: half the error, 14 % more time. Fp32 sums ignore it."""
PLANES = 256
"""Tile + `PLANES`, without a weight: the sums are channels-first (AMD GPUs, `fvm_conv.miopen_conv`)."""


def need_act(op: str, act: int, most: int) -> None:
    """Raise for a code of `_optimize/conv_ops.py` above `most`: a kernel that does not know it computes another one."""
    if not 0 <= act <= most:
        msg = f"{op}: activation {act} is not one of the codes 0 to {most}"
        raise ValueError(msg)


def row_stride(t: torch.Tensor, m: int, n: int, what: str, library: str) -> int:
    """Leading stride of an fp16 matrix after flattening to [m, n], without a view for packed rows."""
    if t.dtype != torch.float16 or t.stride(-1) != 1 or t.numel() != m * n:
        msg = f"{library}: {what} must be fp16 [{m}, {n}] with contiguous rows, got {tuple(t.shape)} {t.dtype}"
        raise ValueError(msg)
    if t.is_contiguous():
        return n
    if t.ndim == 2 and t.shape[1] == n:  # noqa: PLR2004 - [m, n] with strided rows (a column slice): no view
        return t.stride(0)
    try:
        return t.view(m, n).stride(0)
    except RuntimeError:
        msg = f"{library}: {what} rows are not evenly strided: {tuple(t.shape)} / {t.stride()}"
        raise ValueError(msg) from None


def pixel_stride(t: torch.Tensor) -> int:
    """Pixel stride of a channels-last `[N, C, H, W]` view with evenly spaced pixels (e.g. a channel slice), else 0.

    Size-1 dims may carry any stride (PyTorch keeps NCHW strides on 1x1 maps) and are skipped.
    """
    return stride_of(t.shape, t.stride())


def stride_of(shape: Sequence[int], stride: Sequence[int]) -> int:
    """`pixel_stride` of a tensor of this shape and strides."""
    (n, c, h, w), (s0, s1, s2, s3) = shape, stride
    ld = s3 if w > 1 else s2 if h > 1 else s0 if n > 1 else -(-c // 8) * 8
    ok = ld >= c and (c == 1 or s1 == 1) and (h == 1 or s2 == w * ld) and (n == 1 or s0 == h * w * ld)
    return ld if ok else 0


_TILES = {
    0: (128, 128, 1),
    1: (64, 128, 1),
    2: (128, 64, 1),
    3: (64, 64, 1),
    4: (128, 32, 1),
    5: (32, 64, 2),
    6: (32, 32, 4),
    7: (64, 256, 1),
    8: (128, 256, 1),
    12: (192, 48, 1),
    13: (192, 96, 1),
    14: (64, 16, 1),
}
"""Tile: its rows and columns, the groups of warps that split the channels."""
_DENSE = {2, 3, 4, 12, 13, 14}  # the tiles that `fused_conv.h` also has with `Dense` stages
_HALF_RATE = {0: 775, 1: 423, 2: 452, 3: 233, 4: 294, 5: 341, 6: 417, 12: 509, 13: 988, 14: 146}
_FULL_RATE = {0: 775, 1: 500, 2: 496, 3: 275, 4: 367, 5: 341, 6: 518, 7: 852, 8: 1481, 12: 592, 13: 939}
_INTEGRATED = {0: 775, 1: 1155, 2: 496, 3: 272, 4: 378, 5: 340, 6: 371, 7: 871, 12: 585, 13: 1098}
"""The tiles for cards with fp32 sums at half and at full rate, and their costs per stage of 32 weights.

Measured on GEMMs and convs of our models; the choice against the best tile of each, geometric mean. GeForce: 868
on an RTX 5060 Ti, 0.5 % slower; tile 8 is never better. Full rate: 409 on an L4, 0.4 %, which computes at its power
limit, where larger tiles need less power and run at a higher clock; 307 on an A100, which rarely reaches its limit,
1 % without tile 8. Tile 14, for up to 16 output channels: 284 on an RTX 5060 Ti; not measured at full rate, so not
offered there. Integrated GPUs share their memory with the CPU: fitted on a Jetson Orin Nano to 1834 convs and
152 products of ViT blocks, where the choice takes 3.4 % and 1.0 % more time than the best tile (held-out shapes).
"""
_TALL = 192
"""Rows of a tile whose block costs half a stage more: setting it up and storing its output."""
_ROOMY = {(8, 0), (9, 0), (10, 0)}  # compute capabilities with power to spare: A100, H100, B200


@functools.lru_cache(maxsize=4096)
def tile(m: int, n: int, k: int, device: int, *, taps: int = 1) -> int:
    """The tile of a GEMM or conv on CUDA device `device`: M x N output, `k` columns / channels of x, `taps` = R * S.

    + `ACC32` on cards that sum in fp32 at full rate, and for a conv of up to 16 channels on every card: it reads an
    image, a flow or coordinates, where neighbours round alike and the products of ramps cancel (FlowSeek-T's error on
    KITTI 2015: 1.35 px, 2.03 with fp16 sums). A patch embedding as a GEMM asks for it itself (`dpt_fused`'s `image`).
    Tiles 5 and 6 add the sums of parts of the channels, so their results
    differ from the others' in the last bit.
    """
    p = torch.cuda.get_device_properties(device)
    half_rate = half_rate_fp32_acc(torch.device("cuda", device))
    costs = _INTEGRATED if p.is_integrated else _HALF_RATE if half_rate else _FULL_RATE
    acc = 0 if half_rate and not (taps > 1 and k <= 16) else ACC32  # noqa: PLR2004
    if (p.major, p.minor) in _ROOMY:
        costs = {t: c for t, c in costs.items() if t != 8}  # noqa: PLR2004

    if p.is_integrated and k >= 3072 and m * n * k >= 4.2e9:  # noqa: PLR2004
        return acc + 8  # Orin Nano: the last product of a ViT-B's or larger MLP, 4 to 21 % faster than with tile 0
    return acc + cheapest(costs, m, n, k, taps, p.multi_processor_count)


def cheapest(costs: Mapping[int, float], m: int, n: int, k: int, taps: int, sms: int) -> int:  # noqa: PLR0913, PLR0917
    """The tile with the lowest cost on a GPU with `sms` SMs: whole waves count, and half of them their fill."""
    stages, dense = taps * math.ceil(k / 32), 1.1 * math.ceil(taps * k / 32)  # a dense stage takes a tenth longer
    if dense >= stages or taps * k < 32:  # noqa: PLR2004 - `dense` in fused_conv.h
        dense = stages

    def cost(t: int) -> float:
        tm, tn, split = _TILES[t]
        w = -(-m // tm) * -(-n // tn) / sms
        if split > 1 and w > 2:  # noqa: PLR2004 - an SM has memory for two of these blocks
            return math.inf
        most = (dense if t in _DENSE else math.ceil(stages / split)) + (tm == _TALL) / 2
        return (math.ceil(w) + w) * costs[t] * most

    return min(costs, key=cost)


# PyTorch's own: during a model call the names in `torch.nn.functional` hold our drop-ins
torch_linear = inspect.unwrap(F.linear)
torch_attention = inspect.unwrap(F.scaled_dot_product_attention)


@functools.lru_cache
def newer_tensor_cores(device: int) -> bool:
    """Whether this GPU (H100, H200, B200) has tensor-core instructions that NVIDIA's libraries use and we do not."""
    return torch.cuda.get_device_capability(device)[0] in {9, 10}


@functools.lru_cache
def _a100(device: int) -> bool:
    return torch.cuda.get_device_capability(device) == (8, 0)


@functools.lru_cache
def _orin(device: int) -> bool:
    return torch.cuda.get_device_capability(device) == (8, 7)


def by_cublas(device: int, macs: int, k: int, *, plain: bool) -> bool:
    """Whether cuBLAS computes a GEMM of so many multiply-adds, K = `k`, sooner than our kernel.

    On an H100 ours reach 330 TFLOPS and cuBLAS 600, but then an epilogue (not `plain`) is a second launch: 5-10 us
    more, and it reads and writes the output again, which dominates with small K (160: the smallest measured).
    On a Jetson Orin it is faster for the input projection of the attention, which needs no epilogue: 7 to 25 % on an
    Orin Nano for widths up to 1024 and 300 to 2000 tokens, with width 384 also for more; beyond, ours is.
    An A100 only profits with long K, the last product of a large ViT: few tiles, which do not fill its 108 SMs.
    On AMD GPUs cuBLAS is hipBLASLt, faster for large products and long rows, most of all with exactly 1024 channels,
    where our reads compete for the same cache lines (196 x 1016 -> 3072 67 us, 1024 98, 1032 70). RX 7900 XTX in a
    graph, epilogue included, weights not in the caches: 196 x 1024 -> 4096 45 us, ours 113; 197 x 3072 -> 768 37 and
    74; 577 x 384 -> 1536 55 and 41. Of 110 products of ViTs (64 to 1370 tokens, widths 384 to 1536) the choice takes
    2 % more time than the better one.
    """
    if torch.version.hip:
        return k >= 1024 or (k >= 768 and macs > 4e8)  # noqa: PLR2004
    if _a100(device):
        return k >= 4096  # noqa: PLR2004
    if _orin(device):
        return plain and k <= 1024 and macs >= 4.5e8 and (k <= 384 or macs < 6.3e6 * k)  # noqa: PLR2004
    return newer_tensor_cores(device) and (macs > 7e8 if plain else macs > 1e9 and k >= 160)  # noqa: PLR2004


def products(  # noqa: PLR0913, PLR0917 - the conv's arguments
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    rows: int,
    stride: Sequence[int] = (),
    padding: Sequence[int] = (),
    dilation: Sequence[int] | int = 1,
    *,
    plain: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """x, w and the bias as given, or for a product on a datacentre card or a Jetson Orin: (product, None, bias).

    The product is cuBLAS's x @ w^T + bias (w `[N, K]`; the returned bias is None) or cuDNN's conv without bias, packed
    `[rows, N]`. The kernels of `fused_conv.h` take either; without a weight they run only the epilogue. `plain`: a GEMM
    without one.
    Convs stay ours if they are small or 1 x 1, read a slice of a wider map (cuDNN gets a copy) or have channels not
    divisible by 32 (cuDNN has no newer kernel: 60 x 180 channels take it 446 us and us 250).
    """
    amd, newer = torch.version.hip, newer_tensor_cores(x.get_device())
    if not (amd or newer or _a100(x.get_device()) or _orin(x.get_device())):
        return x, w, bias
    macs, n, k = rows * w.numel(), *w.shape[:2]
    if w.ndim == 2:  # noqa: PLR2004
        cublas = by_cublas(x.get_device(), macs, k, plain=plain)
        return (torch_linear(x, w, bias), None, None) if cublas else (x, w, bias)
    if amd:  # a 1 x 1 conv is a GEMM; MIOpen's others are channels-first
        dense = max(w.shape[2:]) == 1 and set(stride) <= {1} and not any(padding) and x.stride(1) == 1
        if (
            dense
            and x.is_contiguous(memory_format=torch.channels_last)
            and by_cublas(x.get_device(), macs, k, plain=False)
        ):
            return torch_linear(x.permute(0, 2, 3, 1), w.flatten(1), None), None, bias  # the epilogue adds it
        return x, w, bias
    if not newer or macs <= 2e9 or (n | k) % 32 or max(w.shape[2:]) == 1 or x.stride(-1) != k:  # noqa: PLR2004
        return x, w, bias
    conv = torch.conv2d if w.ndim == 4 else torch.conv3d  # noqa: PLR2004
    return conv(x, w, None, stride, padding, dilation), None, bias
