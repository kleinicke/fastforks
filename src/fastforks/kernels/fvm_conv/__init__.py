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
from fastforks.kernels._gemm import STACK, WINOGRAD, products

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

AMD = {"fvm_tiles": "pppiiip", "fvm_volume_conv": "pppiiiiip"}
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
    """Whether `winograd` is the fastest conv of a map `[N, C, H, W]` or a volume `[N, C, D, H, W]` with a weight `w`.

    RX 7900 XTX, conv + bias + ReLU, us: 256 -> 256 channels at 100 x 152 126, ours 264; 384 -> 256 at 248 x 368 918 and
    2172; 128 -> 128 at 544 x 960 1269 and 2074; 512 -> 512 at 65 x 65 with dilation 2 128 and 297. A wide weight's own
    tiles need enough tiles of the map: 2560 -> 1280 at 10 x 14 1217, ours 247. Over 4839 shapes this choice takes 1.4 %
    more than the fastest of the two and MIOpen. The mean error is 1.3e-3 of the mean output, ours 1.8e-4: not for
    64 -> 64, where it saves only 8 %.

    A volume's planes are transformed once for all taps, so it pays with fewer channels: 96 -> 96 at 12 x 62 x 92 with 3
    taps 286, ours 681; 32 -> 32 at 48 x 136 x 240 906 and 1173; 16 -> 16 there 515 and 402. Over 840 shapes this choice
    takes 1.6 % more than the faster of the two, ours alone 74 %.
    """
    (n, c, *d, h, wd), (k, _, *t, _, _) = x, w
    tiles = n * math.prod(d) * -(-h // 4) * -(-wd // 4)
    if c % 8 or 9 * k * math.prod(t) * math.prod(x) < 1.5e9 or tiles < 32:  # noqa: PLR2004
        return False
    if d:
        return c + k >= 48 and tiles >= 8 * n * d[0]  # noqa: PLR2004
    if n * h >= 1 << 17:  # the number of a row of tiles has 16 bits
        return False
    return min(c, k) >= 32 and c + k > 128 and tiles >= 32 + c * k / 58_000  # noqa: PLR2004


def _tiled(x: torch.Tensor, w: torch.Tensor, stride: Sequence[int]) -> bool:
    """Whether `winograd` computes the conv of a map or volume."""
    packed = _CL if x.ndim == 4 else torch.channels_last_3d  # noqa: PLR2004
    return bool(
        torch.version.hip
        and w.shape[-2:] == (3, 3)
        and {*stride[-2:]} == {1}
        and x.is_contiguous(memory_format=packed)
        and w.is_contiguous(memory_format=packed)
        and fits_winograd(x.shape, w.shape)
    )


_BAND = 64 << 20
"""Bytes of a map's transformed tiles that `winograd` holds at once: they stay in the card's cache."""


def winograd(
    x: torch.Tensor, w: torch.Tensor, padding: Sequence[int], dilation: Sequence[int] = (1, 1)
) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor]]:
    """On AMD GPUs, a 3 x 3 conv by F(4 x 4, 3 x 3): `launches` of its tiles and filters for `_gemm.WINOGRAD`.

    In parts of some rows of tiles, each with the C of its geometry: 8 * (the first row << 12 | how many). With a
    dilation the pixels of a tile are as far apart as the filter's. A volume `[N, C, D, H, W]` with a weight
    `[K, C, T, 3, 3]`: a part has those rows of all planes, transformed once for the T outputs that take them.
    """
    n, c, *d, h, wd = x.shape
    k, _, *t = w.shape[:-2]
    (ph, pw), (dh, dw) = padding[-2:], dilation
    p, q = h + 2 * (ph - dh), wd + 2 * (pw - dw)
    planes, down, across = n * d[0] if d else 1, -(-p // (4 * dh)) * dh, -(-q // (4 * dw)) * dw
    down, wide = down if d else n * down, _up16(c)
    rows = max(1, min(4095, down, _BAND // (2 * 36 * planes * across * wide)))
    g, run = (ctypes.c_int * 11)(planes, h, wd, c, *(t or [1]), ph, pw, dh, dw, p, q), load(x.device).tiles

    def transform(v: torch.Tensor, y: torch.Tensor, first: int, count: int, *, filters: bool = False) -> None:
        if rc := run(v.data_ptr(), y.data_ptr(), g, filters, first, count, current_stream()):
            msg = f"fvm_tiles failed with code {rc}: {(*x.shape,)} * {(*w.shape,)}"
            raise RuntimeError(msg)

    taps = torch.empty((_up16(k), 36, math.prod(t) * wide), dtype=x.dtype, device=x.device)
    tiles = torch.empty((planes, _up16(rows * across), 36, wide), dtype=x.dtype, device=x.device)
    transform(w, taps, 0, k, filters=True)
    for first in range(0, down, rows):
        count = min(rows, down - first)
        transform(x, tiles, first, count)
        yield WINOGRAD | STACK * bool(d) | c // 8 << 12, (first << 12 | count) << 3, tiles, taps


def volume_conv(p: BrickConv, w: torch.Tensor, *, moments: bool) -> torch.Tensor | None:
    """On AMD GPUs, `conv_ops.conv_brick` by `winograd`'s tiles; returns its moments `[N, runs, K, 4]`."""
    lib, stream, wide = load(w.device), current_stream(), _up16(p.C)
    start, across, down = max(p.first - 1, 0), -(-p.W // 4), -(-p.H // 4)
    planes = min(p.first + p.O + 1, p.D) - start  # those the outputs read
    rows = max(1, min(4095, down, _BAND // max(1, 2 * 36 * p.N * planes * across * wide)))
    parts = [(first, min(rows, down - first)) for first in range(0, down, rows)]
    runs = [p.O * -(-count * across // 32) for _, count in parts]
    p.runs = sum(runs)
    sums = torch.empty((p.N, p.runs, p.K, 4), device=w.device) if moments else None
    p.moments = None if sums is None else sums.data_ptr()
    taps = torch.empty((_up16(p.K), 36, 3 * wide), dtype=w.dtype, device=w.device)
    tiles = torch.empty((p.N * planes, _up16(rows * across), 36, wide), dtype=w.dtype, device=w.device)
    g = (ctypes.c_int * 11)(1, 3, 3, p.C, 3, 1, 1, 1, 1, 1, 1)
    rc, run = lib.tiles(w.data_ptr(), taps.data_ptr(), g, 1, 0, p.K, stream), 0
    for (first, count), more in zip(parts, runs, strict=True):
        args = ctypes.addressof(p), tiles.data_ptr(), taps.data_ptr(), start, planes, first, count, run, stream
        rc, run = rc or lib.volume_conv(*args), run + more
    if rc:
        msg = f"fvm_volume_conv failed with code {rc}: {[p.N, p.C, p.D, p.H, p.W]} * {(*w.shape,)}"
        raise RuntimeError(msg)
    return sums


def _up16(n: int) -> int:
    return -(n // -16) * 16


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
    if not exact and _tiled(x, w, stride):
        return winograd(x, w, padding, dilation)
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
    (n, c, *planes), rest, geometry = x.shape, (*w.shape[:1], *w.shape[2:], *padding, *stride), ctypes.c_int * 15
    if _tiled(x, w, stride):
        return ((flag, geometry(n, *planes, part, *rest), y, taps) for flag, part, y, taps in winograd(x, w, padding))
    sums, weight, _ = products(x, w, bias, n * math.prod(size), stride, padding)
    return ((0, geometry(n, *planes, c, *rest), sums, weight),)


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
