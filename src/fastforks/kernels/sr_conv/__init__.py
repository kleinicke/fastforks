"""3x3 convolutions over channel slices of a packed NHWC buffer with fused dense-block epilogues (`sr_conv.cu`).

For the RRDB networks (Real-ESRGAN / ESRGAN): a growth conv reads the block's first channels in place and stores bias +
LeakyReLU(0.2) into its own slice; conv5 adds the block's (and the RRDB's) scaled residual. Also any dense 3x3 conv +
bias + LeakyReLU(0.2) (FILM), per-channel PReLU (SRVGGNetCompact), SiLU or SPAN's gated residual: one pass instead of
a cuDNN conv and a separate activation. fp16 accumulation, as the `cudnn_hacc` convolutions it replaces. The problem
size is a runtime argument: nothing is compiled or tuned per size; the tile shape follows a fixed rule of the output
width and pixel count (`_tile`).
"""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path
from typing import TYPE_CHECKING

from fastforks._core.kernels import current_stream, shared_library

if TYPE_CHECKING:
    import torch


class SrArgs(ctypes.Structure):
    """Epilogue arguments (`struct SrArgs` in sr_conv.cu). Null pointers are 0."""

    _fields_ = (
        ("mode", ctypes.c_int),
        ("scale", ctypes.c_float),
        ("scale2", ctypes.c_float),
        ("bias", ctypes.c_void_p),
        ("d", ctypes.c_void_p),
        ("ds", ctypes.c_longlong),
        ("r", ctypes.c_void_p),
        ("rs", ctypes.c_longlong),
        ("r2", ctypes.c_void_p),
        ("r2s", ctypes.c_longlong),
        ("d2", ctypes.c_void_p),
        ("d2s", ctypes.c_longlong),
    )


def _pixel_stride(t: torch.Tensor) -> int:
    """The pixel stride of an fp16 NHWC view `[N, C, H, W]` with unit channel stride; ValueError otherwise."""
    n, _, h, w = t.shape
    s = t.stride(3)
    if (
        t.dtype.itemsize != 2  # noqa: PLR2004 - fp16
        or t.stride(1) != 1
        or s % 8
        or (h > 1 and t.stride(2) != w * s)
        or (n > 1 and t.stride(0) != h * w * s)
        or t.data_ptr() % 16
    ):
        msg = "sr_conv: expected an fp16 NHWC channel slice (unit channel stride, pixel stride % 8, 16-byte aligned)"
        raise ValueError(msg)
    return s


class SrConvs:
    """The loaded shared library.

    Attributes:
        tag: `name@build_id:target`.
    """

    def __init__(self, device: torch.device) -> None:
        """Load the library for `device`.

        Raises:
            KernelUnavailableError: No usable binary for this GPU / driver.
        """
        self.lib, self.tag = shared_library(Path(__file__).with_name("manifest.toml"), device)
        self.orin = _is_orin(device)
        self.lib.sr_conv3x3.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_longlong,
            ctypes.c_void_p,
            *[ctypes.c_int] * 5,
            ctypes.POINTER(SrArgs),
            ctypes.c_void_p,
        ]

    def conv(  # noqa: PLR0913 - the epilogue operands
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        out: torch.Tensor,
        *,
        residual: torch.Tensor | None = None,
        scale: float = 0.2,
        outer: torch.Tensor | None = None,
        outer_scale: float = 0.2,
        copy: torch.Tensor | None = None,
        prelu: torch.Tensor | None = None,
        silu: bool = False,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`out = leaky(conv(x) + bias, scale)` (`scale` 0: ReLU), PReLU (with `prelu`) or a residual epilogue.

        With `residual`: `o = scale (conv(x) + bias) + residual`, then `outer_scale o + outer` with `outer`; `copy`: a
        second destination of the result. `prelu`: `[K]` fp16 slopes; negative values are multiplied by their channel's
        slope in fp16 (`sr_ops.bias_activation`'s rounding). `silu`: SiLU instead of the leaky ReLU; `gate`: SPAN's
        gated residual `(v + gate) * (sigmoid(v) - 0.5)` (`sr_ops.residual(attention=True)`'s rounding).

        `x`, `out`, `residual`, `outer`: fp16 NHWC views (channel slices of packed buffers allowed) of one batch and
        size; `weight` `[K, C, 3, 3]` fp16 channels-last, `bias` `[K]` fp16. `out` must not overlap `x`; it may be
        `gate` itself (each element is read before it is written, by the same thread).

        Raises:
            ValueError: Unsupported layout or shape.
            RuntimeError: The kernel failed (a CUDA error).
        """
        n, c, h, w = x.shape
        k = weight.shape[0]
        if (
            weight.shape != (k, c, 3, 3)
            or not weight.is_contiguous(memory_format=_channels_last())
            or bias.shape != (k,)
            or not bias.is_contiguous()
            or bias.dtype != x.dtype
            or out.shape != (n, k, h, w)
            or (copy is not None and copy.shape != out.shape)
            or (prelu is not None and (residual is not None or prelu.shape != (k,) or prelu.dtype != x.dtype))
            or (prelu is not None and (not prelu.is_contiguous() or prelu.data_ptr() % 16))
            or sum((residual is not None, prelu is not None, silu, gate is not None)) > 1
            or (gate is not None and gate.shape != out.shape)
            or c % 8
            or k % 8
            or any(t.data_ptr() % 16 for t in (weight, bias))
        ):
            msg = f"sr_conv: unsupported conv {tuple(x.shape)} * {tuple(weight.shape)} -> {tuple(out.shape)}"
            raise ValueError(msg)
        e = SrArgs(0, scale, outer_scale, bias.data_ptr(), out.data_ptr(), _pixel_stride(out))
        if residual is not None:
            e.mode, e.r, e.rs = 1, residual.data_ptr(), _pixel_stride(residual)
            if outer is not None:
                e.r2, e.r2s = outer.data_ptr(), _pixel_stride(outer)
        if prelu is not None:
            e.mode, e.r = 2, prelu.data_ptr()
        if silu:
            e.mode = 3
        if gate is not None:
            e.mode, e.r, e.rs = 4, gate.data_ptr(), _pixel_stride(gate)
        if copy is not None:
            e.d2, e.d2s = copy.data_ptr(), _pixel_stride(copy)
        cfg = _tile(k, n * h * w, orin=self.orin)
        rc = self.lib.sr_conv3x3(
            cfg, x.data_ptr(), _pixel_stride(x), weight.data_ptr(), n, h, w, c, k, ctypes.byref(e), current_stream()
        )
        if rc:
            msg = f"sr_conv: conv {tuple(x.shape)} * {tuple(weight.shape)} failed (code {rc})"
            raise RuntimeError(msg)
        return out


_WIDE_PIXELS = 128 * 128  # output pixels from which the 256-row tiles win


def _is_orin(device: torch.device) -> bool:
    import torch  # noqa: PLC0415 - only needed at run time

    return torch.cuda.get_device_capability(device) == (8, 7)


def _tile(k: int, pixels: int, *, orin: bool = False) -> int:
    """The tile configuration of `sr_conv3x3` for `k` output channels and `pixels` output pixels (batch included).

    RTX 5060 Ti, 3x3 convs: 64 -> 32 0.391 -> 0.349 ms (cfg 1 -> 2), 128 -> 128 at 2 x 540 x 960 5.80 (4) -> 4.37 (8).
    33 to 64 output channels take cfg 4 (its 32 x 32 warp tiles carry the PReLU / SiLU / gate epilogues better than
    cfg 9's 32 x 64: 48 -> 48 at 512 x 512 gate 0.449 -> 0.343 ms, SiLU 0.360 -> 0.302; whole models span-x4 512 x 512
    9.28 -> 7.88 ms, realesr-general-x4v3 13.25 -> 12.03, realesrgan-x4plus 256 x 256 53.5 -> 53.0, FILM / GIMM-VFI /
    InSPyReNet tied; results/kgap_trt/span/RESULTS.md). cfg 4, 7, 8 and 9 sum in the same order (bit-identical
    results); cfg 1 and 2 differ by fp16 rounding (K tile 64 vs 32).

    Jetson Orin (8 SMs): cfg 7's 256-row tiles for 33 to 64 output channels from 128 x 128 pixels, 64 -> 64 at
    512 x 512 3.05 -> 2.55 ms; realesr-general-x4v3 512 x 512 110.9 -> 97.4 ms.
    """
    if k <= 32:  # noqa: PLR2004 - growth convs
        return 2 if pixels >= _WIDE_PIXELS else 1
    if k <= 64:  # noqa: PLR2004 - conv5, conv_body, FILM's 64-channel convs, SRVGGNetCompact, SPAN
        return 7 if orin and pixels >= _WIDE_PIXELS else 4
    return 8


def _channels_last() -> torch.memory_format:
    import torch  # noqa: PLC0415 - only needed at run time

    return torch.channels_last


@functools.cache
def _load(device: torch.device) -> SrConvs:
    return SrConvs(device)


def load(device: torch.device) -> SrConvs:
    """Load the library for `device` (once per device).

    Raises:
        KernelUnavailableError: No usable binary for this GPU / driver.
    """
    return _load(device)
