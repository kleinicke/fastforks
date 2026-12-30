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
from fastforks.kernels._gemm import WINOGRAD, products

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

AMD = {"fvm_tiles": "pppiiip"}
"""Only in the build for AMD GPUs (`fvm_conv.hip.cu`)."""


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


def fits_winograd(x: Sequence[int], w: Sequence[int]) -> bool:
    """Whether `winograd` is the fastest conv of a map `[N, C, H, W]` with a weight `[K, C, 3, 3]`.

    RX 7900 XTX, conv + bias + ReLU, us: 256 -> 256 channels at 100 x 152 126, ours 264; 384 -> 256 at 248 x 368 918 and
    2172; 128 -> 128 at 544 x 960 1269 and 2074; 512 -> 512 at 65 x 65 with dilation 2 128 and 297. A wide weight's own
    tiles need enough tiles of the map: 2560 -> 1280 at 10 x 14 1217, ours 247. Over 4839 shapes this choice takes 1.4 %
    more than the fastest of the two and MIOpen. The mean error is 1.3e-3 of the mean output, ours 1.8e-4: not for
    64 -> 64, where it saves only 8 %.
    """
    n, c, h, wd = x
    k, tiles = w[0], n * -(-h // 4) * -(-wd // 4)
    if c % 8 or n * h >= 1 << 17:  # the number of a row of tiles has 16 bits
        return False
    return min(c, k) >= 32 and c + k > 128 and 9 * k * math.prod(x) >= 1.5e9 and tiles >= 32 + c * k / 58_000  # noqa: PLR2004


_BAND = 64 << 20
"""Bytes of a map's transformed tiles that `winograd` holds at once: they stay in the card's cache."""


def winograd(
    x: torch.Tensor, w: torch.Tensor, stride: Sequence[int], padding: Sequence[int], dilation: Sequence[int] = (1, 1)
) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor]]:
    """On AMD GPUs, a 3 x 3 conv by F(4 x 4, 3 x 3): `launches` of its tiles and filters for `_gemm.WINOGRAD`.

    In parts of some rows of tiles, each with the C of its geometry: 8 * (the first row << 12 | how many). A volume
    `[N, C, D, H, W]` with a weight `[K, C, T, 3, 3]`: the O output planes of all N as maps of `T * C` channels, those
    of each one's T input planes. With a dilation the pixels of a tile are as far apart as the filter's.
    """
    n, c, *_, h, wd = x.shape
    k, flat = w.shape[0], x.dim() == 4  # noqa: PLR2004
    d, t, step, pt = (1, 1, 1, 0) if flat else (x.shape[2], w.shape[2], stride[0], padding[0])
    (ph, pw), (dh, dw), o = padding[-2:], dilation, (d + 2 * pt - t) // step + 1
    p, q = h + 2 * (ph - dh), wd + 2 * (pw - dw)
    down, across = n * o * -(-p // (4 * dh)) * dh, -(-q // (4 * dw)) * dw
    wide = -(t * c // -16) * 16  # tiles and channels are padded to 16
    rows = max(1, min(4095, down, _BAND // (2 * 36 * across * wide)))
    g, run = (ctypes.c_int * 14)(d, h, wd, c, t, o, step, pt, ph, pw, dh, dw, p, q), load(x.device).tiles

    def transform(v: torch.Tensor, y: torch.Tensor, first: int, count: int, *, filters: bool = False) -> None:
        if rc := run(v.data_ptr(), y.data_ptr(), g, filters, first, count, current_stream()):
            msg = f"fvm_tiles failed with code {rc}: {(*x.shape,)} * {(*w.shape,)}"
            raise RuntimeError(msg)

    taps, tiles = (
        torch.empty((-(m // -16) * 16, 36, wide), dtype=x.dtype, device=x.device) for m in (k, rows * across)
    )
    transform(w, taps, 0, k, filters=True)
    for first in range(0, down, rows):
        count = min(rows, down - first)
        transform(x, tiles, first, count)
        yield WINOGRAD | t * c // 8 << 12, (first << 12 | count) << 3, tiles, taps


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

    Each: the flag of its tile, the C of its geometry, and x and w, their transformed tiles and filters, or the sums
    and `None`.
    """
    fits = not exact and torch.version.hip and w.shape[2:] == (3, 3) and {*stride} == {1}
    if fits and all(v.is_contiguous(memory_format=_CL) for v in (x, w)) and fits_winograd(x.shape, w.shape):
        return winograd(x, w, stride, padding, dilation)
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
        return ((flag, geometry(*g, part, *rest), y, taps) for flag, part, y, taps in winograd(x, w, stride, padding))
    sums, weight, _ = products(x, w, bias, n * math.prod(size), stride, padding)
    return ((0, geometry(n, *planes, c, k, *taps, *padding, *stride), sums, weight),)


def fits_winograd3d(x: torch.Tensor, w: torch.Tensor, stride: Sequence[int], outputs: int) -> bool:
    """`fits_winograd` of a volume `[N, C, D, H, W]`: `outputs` (N * O) maps of `T * C` channels.

    RX 7900 XTX, us: 96 -> 96 channels at 12 x 62 x 92 with 3 taps 295, ours 685; 48 -> 48 at 24 x 124 x 184 849 and
    1245; 32 -> 64 at 48 x 136 x 240 1765 and 2390; 32 -> 32 there 1384 and 1067.
    """
    _, c, taps, *size = w.shape
    return bool(
        torch.version.hip
        and size == [3, 3]
        and {*stride[1:]} == {1}
        and c % 8 == 0
        and all(v.is_contiguous(memory_format=torch.channels_last_3d) for v in (x, w))
        and fits_winograd((outputs, taps * c, *x.shape[3:]), w.shape)
    )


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
