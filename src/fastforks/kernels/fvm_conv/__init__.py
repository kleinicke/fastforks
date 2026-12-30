"""Conv kernels of the CNNs (`fvm_conv.cu`, `fvm_deconv.cu`; fp16 NHWC).

Conv / GEMM (`fused_conv.h`), transposed conv with bias or BatchNorm, residual and activation in one pass,
3x3x3 conv of few channels (`brick_conv.h`), these terms on their own, max pool and the fp32 NCHW -> fp16 NHWC8
input conversion. The tensor-level wrappers (checks, allocation) are in `fastforks._optimize.conv_ops`; this module only
loads the library and declares the C signatures.
"""

from __future__ import annotations

import ctypes
import functools
import math
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.kernels import cuda_device, current_stream, shared_library
from fastforks.kernels._gemm import PLANES, WINOGRAD, products

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from types import ModuleType

_CL = torch.channels_last
_CTYPES = {
    "p": ctypes.c_void_p,
    "i": ctypes.c_int,
    "l": ctypes.c_longlong,
    "f": ctypes.c_float,
}

FUSED = struct.Struct("@10P21i2f")
"""The argument of `fvm_conv_fused` (`FusedArgs` in fvm_conv.cu); packed ones cost less host time than 30 arguments."""
EPILOGUE = struct.Struct("@7Pq6i2f")
"""The argument of `fvm_epilogue` (`Epilogue` in fvm_conv.cu)."""
SIGNATURES = {
    "fvm_conv_fused": "pp",
    "fvm_conv3d": "i" + "p" * 8 + "iip",
    "fvm_deconv": "i" + "p" * 8 + "iiip",
    "fvm_brick_conv": "pip",
    "fvm_brick_runs": "p",
    "fvm_brick_norm": "ppppiiifp",
    "fvm_epilogue": "pp",
    "fvm_maxpool": "ppiiiiiiiiiiiip",
    "fvm_input_nhwc8": "ppiiilp",
}

AMD = {"fvm_to_planes": "ppiiiiiiiiiip", "fvm_tiles": "pppiiip"}
"""Only in the build for AMD GPUs (`fvm_conv.hip.cu`)."""
_STACKED = 128 << 20
"""Bytes of the stacked planes of a volume that `miopen_conv3d` computes at once."""


class Volume(ctypes.Structure):
    """The input of a `BrickConv` (`brick_conv.h`)."""

    _fields_ = (
        ("x", ctypes.c_void_p * 2),
        ("scale", ctypes.c_void_p * 2),
        ("slope", ctypes.c_float * 2),
        ("C", ctypes.c_int * 2),
        ("D", ctypes.c_int * 2),
        ("up", ctypes.c_int * 3),
    )


class BrickConv(ctypes.Structure):
    """The argument of `fvm_brick_conv` (`brick_conv.h`)."""

    _fields_ = (
        ("x", Volume),
        *((name, ctypes.c_void_p) for name in ("w", "bias", "scale", "shift", "res", "y", "moments")),
        *(
            (name, ctypes.c_int)
            for name in ("N", "D", "H", "W", "C", "K", "O", "first", "act", "after", "stages", "run", "runs")
        ),
    )


class FvmLibrary:
    """A loaded fvm kernel library: the `extern "C"` functions as attributes with their argument types set.

    Attributes:
        tag: `name@build_id:target`.
    """

    def __init__(self, manifest: Path, device: torch.device, signatures: Mapping[str, str]) -> None:
        """Load the library for `device`.

        Raises:
            KernelUnavailableError: No usable binary for this GPU / driver.
        """
        self.lib, self.tag = shared_library(manifest, device)
        for name, sig in signatures.items():
            f = getattr(self.lib, name)
            f.argtypes = [_CTYPES[c] for c in sig]
            f.restype = ctypes.c_int
            setattr(self, name.removeprefix("fvm_"), f)

    def __getattr__(self, name: str) -> Callable[..., int]:
        """Typing hook only: the entry points are instance attributes set in `__init__`."""
        raise AttributeError(name)


@functools.cache
def _load(device: torch.device) -> FvmLibrary:
    signatures = SIGNATURES | AMD if torch.version.hip else SIGNATURES
    return FvmLibrary(Path(__file__).with_name("manifest.toml"), device, signatures)


def load(device: torch.device) -> FvmLibrary:
    """Load the library for `device` (once per device).

    Raises:
        KernelUnavailableError: No usable binary for this GPU / driver.
    """
    return _load(cuda_device(device))


def _to_planes(  # noqa: PLR0913, PLR0917 - the depth's geometry
    x: torch.Tensor,
    taps: int = 1,
    stride: int = 1,
    pad: int = 0,
    first: int = 0,
    count: int | None = None,
    rows: int = 0,
) -> torch.Tensor:
    """A packed channels-last fp16 map `[N, C, H, W]` as a channels-first one.

    A volume `[N, C, D, H, W]`: of each output plane the `taps` input planes, stacked: `[count, taps * C, H, W]`, the
    output planes of all N in a row from `first` on (all by default). `rows`: zero rows above and below each plane.
    """
    n, c, *_, h, w = x.shape
    d = x.shape[2] if x.dim() == 5 else 1  # noqa: PLR2004 - NCDHW
    o = (d + 2 * pad - taps) // stride + 1
    count = n * o if count is None else count
    y = torch.empty((count, taps * c, h + 2 * rows, w), dtype=x.dtype, device=x.device)
    geometry = d, c, h * w, taps, o, stride, pad, first, count, rows * w
    if rc := load(x.device).to_planes(x.data_ptr(), y.data_ptr(), *geometry, current_stream()):
        msg = f"fvm_to_planes failed with code {rc}: {(*x.shape,)}"
        raise RuntimeError(msg)
    return y


def fits_miopen(x: Sequence[int], w: Sequence[int]) -> bool:
    """Whether MIOpen's conv of a map `[N, C, H, W]` with a weight `[K, C, 3, 3]` is faster, layout changes included.

    RX 7900 XTX, conv + bias + ReLU, us: 256 -> 256 channels at 100 x 152 180, ours 299; 384 -> 256 at 248 x 368 1333
    and 1953; 512 -> 128 at 128 x 128 197 and 425; 64 -> 96 at 248 x 368 135 and 187; 512 -> 512 at 25 x 38 94 and 76.
    Its mean error is 1.2e-3 of the mean output, ours 1.8e-4: not for 64 -> 64, where it saves only 15 %.
    """
    return math.prod(x) * w[0] * 9 >= 3e9 and x[1] + w[0] >= 160  # noqa: PLR2004


def fits_miopen3d(x: Sequence[int], w: Sequence[int]) -> bool:
    """`fits_miopen` of a volume's stacked planes `[N * O, T * C, H, W]` and a weight `[K, C, T, 3, 3]`.

    RX 7900 XTX, us: 96 -> 96 channels at 12 x 62 x 92 386, ours 762; 72 -> 32 at 16 x 256 x 384 3991 and 6995; 64 -> 64
    at 24 x 128 x 188 1769 and 1948; 48 -> 48 at 24 x 124 x 184 1032 and 971; 32 -> 32 there 543 and 406.
    """
    return math.prod(x) * w[0] * 9 >= 3e9 and w[1] >= 64  # noqa: PLR2004


def _edge(size: Sequence[int], padding: Sequence[int]) -> int:
    """Zero rows that the planes `[H, W]` get above and below instead of MIOpen's padding, 0: none.

    Its Winograd kernels are slow on planes of 2^n pixels, whose channels compete for the same cache lines. RX 7900 XTX,
    128 -> 64 channels, us: 512 x 512 770, 511 x 512 310, 512 x 512 with rows of our own 300; 256 -> 256 at 64 x 64 146
    and 55 with one row more. Of all sizes from 508 to 517 rows only 512 is slow.
    """
    h, w = size
    return padding[0] if (h * w).bit_count() == 1 and w % 8 == 0 else 0


def miopen_conv(x: torch.Tensor, w: torch.Tensor, stride: Sequence[int], padding: Sequence[int]) -> torch.Tensor | None:
    """On AMD GPUs, a large 3 x 3 conv without bias by MIOpen: channels-first sums for `_gemm.PLANES`, else `None`.

    Its Winograd kernels are channels-first only, and compute larger tiles than ours.
    """
    if (
        not torch.version.hip
        or w.shape[2:] != (3, 3)
        or {*stride} != {1}
        or not x.is_contiguous(memory_format=torch.channels_last)
        or x.is_contiguous()
        or not fits_miopen(x.shape, w.shape)
    ):
        return None
    rows = _edge(x.shape[2:], padding)
    return torch.conv2d(_to_planes(x, rows=rows), _to_planes(w), None, 1, (padding[0] - rows, padding[1]))


def fits_winograd(x: Sequence[int], w: Sequence[int]) -> bool:
    """Whether `winograd` is the fastest conv of a map `[N, C, H, W]` with a weight `[K, C, 3, 3]`.

    RX 7900 XTX, conv + bias + ReLU, us: 256 -> 256 channels at 100 x 152 124, MIOpen 176; 384 -> 256 at 248 x 368 993
    and 1338; 640 -> 640 at 62 x 93 212 and 401; 256 -> 64 at 646 x 645 1503, ours 2159; but 96 -> 192 at 324 x 485 1076
    and 705. On few pixels a wide weight's own tiles cost more than they save: 2560 -> 1280 at 8 x 12 435, ours 172.
    Over 2434 shapes this choice (with `fits_miopen`) takes 2 % more than the fastest, without this kernel 20 %. Its
    mean error is MIOpen's: 1.1e-3 of the mean output.
    """
    pixels, c, k = x[0] * math.prod(x[2:]), x[1], w[0]
    macs, few = pixels * c * k * 9, min(c, k)
    if c % 8 or x[0] * x[2] >= 1 << 17:  # the number of a row of tiles has 16 bits
        return False
    if few < 128:  # noqa: PLR2004
        return few >= 64 and c + k >= 320 and macs >= 2e10  # noqa: PLR2004
    return macs >= 2e9 and (pixels >= 384 or c * k < 930_000)  # noqa: PLR2004


_BAND = 64 << 20
"""Bytes of the transformed tiles and sums of a map that `winograd` holds at once: they stay in the card's cache."""
_STRIP = 32 << 20
"""The same of a weight's filters, for a map in one part and a weight that needs three times as much."""


def winograd(
    x: torch.Tensor, w: torch.Tensor, stride: Sequence[int], padding: Sequence[int]
) -> Iterator[tuple[int, torch.Tensor]]:
    """On AMD GPUs, a 3 x 3 conv without bias by F(4 x 4, 3 x 3): the sums `[36, tiles, K]` for `_gemm.WINOGRAD`.

    In parts of some rows of tiles, each with the C of its geometry: 8 * (the first row << 12 | how many). A volume
    `[N, C, D, H, W]` with a weight `[K, C, T, 3, 3]`: the O output planes of all N as maps of `T * C` channels, those
    of each one's T input planes.
    """
    n, c, *_, h, wd = x.shape
    k, flat = w.shape[0], x.dim() == 4  # noqa: PLR2004
    d, t, step, pt = (1, 1, 1, 0) if flat else (x.shape[2], w.shape[2], stride[0], padding[0])
    (ph, pw), o = padding[-2:], (d + 2 * pt - t) // step + 1
    p, q = h + 2 * ph - 2, wd + 2 * pw - 2
    down, across = n * o * -(-p // 4), -(-q // 4)
    rows = max(1, min(4095, _BAND // (2 * 36 * across * (t * c + k))))
    g, tiles = (ctypes.c_int * 12)(d, h, wd, c, t, o, step, pt, ph, pw, p, q), load(x.device).tiles

    def transformed(v: torch.Tensor, first: int, count: int, *, filters: bool = False) -> torch.Tensor:
        y = torch.empty((36, count if filters else count * across, t * c), dtype=x.dtype, device=x.device)
        if rc := tiles(v.data_ptr(), y.data_ptr(), g, filters, first, count, current_stream()):
            msg = f"fvm_tiles failed with code {rc}: {(*x.shape,)} * {(*w.shape,)}"
            raise RuntimeError(msg)
        return y

    if rows < down:
        taps = transformed(w, 0, k, filters=True).transpose(1, 2)
        for first in range(0, down, rows):
            count = min(rows, down - first)
            yield (first << 12 | count) << 3, torch.bmm(transformed(x, first, count), taps)
        return
    parts, sums = transformed(x, 0, down), torch.empty((36, down * across, k), dtype=x.dtype, device=x.device)
    each = 2 * 36 * t * c  # bytes of a filter
    step = max(64, _STRIP // each // 64 * 64) if k * each > 3 * _STRIP else k
    for i in range(0, k, step):
        taps = transformed(w[i : i + step], 0, min(step, k - i), filters=True)
        torch.bmm(parts, taps.transpose(1, 2), out=sums[:, :, i : i + step])
    yield down << 3, sums


def launches(  # noqa: PLR0913, PLR0917 - the conv's arguments
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    rows: int,
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int] = (1, 1),
    *,
    exact: bool = False,
) -> Iterable[tuple[int, int, torch.Tensor, torch.Tensor | None]]:
    """What `fused_conv.h` computes a conv of maps from (`rows`: its pixels): one launch, or one per part of the output.

    Each: the flag of its tile, the C of its geometry, and x and w, or a faster conv's sums and `None`.
    """
    if not exact and torch.version.hip and w.shape[2:] == (3, 3) and {*stride, *dilation} == {1}:
        if all(v.is_contiguous(memory_format=_CL) for v in (x, w)) and fits_winograd(x.shape, w.shape):
            return ((WINOGRAD, part, sums, None) for part, sums in winograd(x, w, stride, padding))
        if (sums := miopen_conv(x, w, stride, padding)) is not None:
            return ((PLANES, x.shape[1], sums, None),)
    sums, weight, _ = products(x, w, bias, rows, stride, padding, dilation)
    return ((0, x.shape[1], sums, weight),)


def launches3d(  # noqa: PLR0913, PLR0917 - the conv's arguments
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    size: Sequence[int],
    stride: Sequence[int],
    padding: Sequence[int],
) -> Iterable[tuple[int, ctypes.Array[ctypes.c_int], torch.Tensor, torch.Tensor | None]]:
    """`launches` of a volume, packed channels-last, to the output `size` `(O, P, Q)`: with the whole geometry."""
    (n, c, *planes), (k, _, *taps) = x.shape, w.shape
    outputs, geometry = n * size[0], ctypes.c_int * 15
    if fits_winograd3d(x, w, stride, outputs):
        g = n, size[0], *planes[1:]
        rest = k, 1, 3, 3, 0, *padding[1:], 1, 1, 1
        return ((WINOGRAD, geometry(*g, part, *rest), y, None) for part, y in winograd(x, w, stride, padding))
    sums, weight, _ = products(x, w, bias, n * math.prod(size), stride, padding)
    return ((0, geometry(n, *planes, c, k, *taps, *padding, *stride), sums, weight),)


def fits_winograd3d(x: torch.Tensor, w: torch.Tensor, stride: Sequence[int], outputs: int) -> bool:
    """`fits_winograd` of a volume `[N, C, D, H, W]`: `outputs` (N * O) maps of `T * C` channels.

    RX 7900 XTX, us: 192 -> 192 channels at 6 x 31 x 46 121, MIOpen 192; 128 -> 128 with 5 taps at 12 x 62 x 92 670 and
    861; 96 -> 96 there with 3 taps 369 and 337.
    """
    _, c, taps, *size = w.shape
    return bool(
        torch.version.hip
        and size == [3, 3]
        and {*stride[1:]} == {1}
        and all(v.is_contiguous(memory_format=torch.channels_last_3d) for v in (x, w))
        and fits_winograd((outputs, taps * c, *x.shape[3:]), w.shape)
    )


def miopen_conv3d(
    x: torch.Tensor, w: torch.Tensor, stride: Sequence[int], padding: Sequence[int], outputs: int
) -> Iterator[tuple[int, torch.Tensor]] | None:
    """`miopen_conv` of a volume, as a 2-D conv whose channels are the `T` input planes' of each output plane.

    `(first, sums)`: the sums of some of the `outputs` output planes of all N in a row, from `first` on. In parts: the
    stacked planes are `T` times the input.
    """
    k, c, taps, *size = w.shape
    if (
        not torch.version.hip
        or size != [3, 3]
        or {*stride[1:]} != {1}
        or fits_winograd3d(x, w, stride, outputs)
        or not fits_miopen3d((outputs, taps * c, *x.shape[3:]), w.shape)
    ):
        return None
    planes = max(1, _STACKED // (2 * taps * c * math.prod(x.shape[3:])))
    weight, rows = _to_planes(w, taps).view(k, taps * c, 3, 3), _edge(x.shape[3:], padding[1:])

    def parts() -> Iterator[tuple[int, torch.Tensor]]:
        for first in range(0, outputs, planes):
            stacked = _to_planes(x, taps, stride[0], padding[0], first, min(planes, outputs - first), rows)
            yield first, torch.conv2d(stacked, weight, None, 1, (padding[1] - rows, padding[2]))

    return parts()


@functools.cache
def _conv_ops() -> ModuleType:
    from fastforks._optimize import conv_ops  # noqa: PLC0415 - imports this module

    return conv_ops


def linear(
    input: torch.Tensor,  # noqa: A002 - PyTorch's name
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    every: bool = False,
) -> torch.Tensor:
    """`torch.nn.functional.linear`."""
    return _conv_ops().linear(input, weight, bias, every=every)


def max_pool2d(*args: Any, every: bool = False, **kwargs: Any) -> torch.Tensor:  # noqa: ANN401, ARG001 - PyTorch's signature
    """`torch.nn.functional.max_pool2d`."""
    return _conv_ops().max_pool2d(*args, **kwargs)


TORCH_OPS = {"linear": linear, "max_pool2d": max_pool2d}  # `_core.torch_ops`: during a `kernels` call
