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

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from types import ModuleType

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

AMD = {"fvm_to_planes": "ppiiip"}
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


def _to_planes(x: torch.Tensor) -> torch.Tensor:
    """A packed channels-last fp16 map `[N, C, H, W]` as a channels-first one."""
    n, c, h, w = x.shape
    y = torch.empty((n, c, h, w), dtype=x.dtype, device=x.device)
    if rc := load(x.device).to_planes(x.data_ptr(), y.data_ptr(), n, c, h * w, current_stream()):
        msg = f"fvm_to_planes failed with code {rc}: {(*x.shape,)}"
        raise RuntimeError(msg)
    return y


def fits_miopen(x: Sequence[int], w: Sequence[int]) -> bool:
    """Whether MIOpen's conv of a map `[N, C, H, W]` with a weight `[K, C, 3, 3]` is faster, layout changes included.

    RX 7900 XTX, conv + bias + ReLU, us: 256 -> 256 channels at 100 x 152 180, ours 299; 384 -> 256 at 248 x 368 1333
    and 1953; 128 -> 64 at 256 x 256 127 and 154; 512 -> 512 at 25 x 38 94 and 76; 64 -> 64 at 400 x 608 277 and 253.
    Its mean error is 1.2e-3 of the mean output, ours 1.8e-4.
    """
    return math.prod(x) * w[0] * 9 >= 3e9 and x[1] + w[0] >= 192  # noqa: PLR2004


def miopen_conv(
    x: torch.Tensor, w: torch.Tensor, stride: Sequence[int], padding: Sequence[int], dilation: Sequence[int] = (1, 1)
) -> torch.Tensor | None:
    """On AMD GPUs, a large 3 x 3 conv without bias by MIOpen: channels-first sums for `_gemm.PLANES`, else `None`.

    Its Winograd kernels are channels-first only, and compute larger tiles than ours.
    """
    if (
        not torch.version.hip
        or w.shape[2:] != (3, 3)
        or {*stride, *dilation} != {1}
        or not x.is_contiguous(memory_format=torch.channels_last)
        or x.is_contiguous()
        or not fits_miopen(x.shape, w.shape)
    ):
        return None
    return torch.conv2d(_to_planes(x), _to_planes(w), None, 1, padding)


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
