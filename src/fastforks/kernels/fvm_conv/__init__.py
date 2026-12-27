"""Conv kernels of the CNNs (`fvm_conv.cu`, `fvm_deconv.cu`; fp16 NHWC).

Conv / GEMM (`fused_conv.h`), transposed conv with bias or BatchNorm, residual and activation in one pass,
3x3x3 conv of few channels (`brick_conv.h`), these terms on their own, max pool and the fp32 NCHW -> fp16 NHWC8
input conversion. The tensor-level wrappers (checks, allocation) are in `fastforks._optimize.conv_ops`; this module only
loads the library and declares the C signatures.
"""

from __future__ import annotations

import ctypes
import functools
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastforks._core.kernels import cuda_device, shared_library

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from types import ModuleType

    import torch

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
    return FvmLibrary(Path(__file__).with_name("manifest.toml"), device, SIGNATURES)


def load(device: torch.device) -> FvmLibrary:
    """Load the library for `device` (once per device).

    Raises:
        KernelUnavailableError: No usable binary for this GPU / driver.
    """
    return _load(cuda_device(device))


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
