"""3x3 convolutions over channel slices of a packed NHWC buffer with fused dense-block epilogues (`sr_conv.cu`).

For the RRDB networks (Real-ESRGAN / ESRGAN): a growth conv reads the block's first channels in place and stores bias +
LeakyReLU(0.2) into its own slice; conv5 adds the block's (and the RRDB's) scaled residual. Also any dense 3x3 conv +
bias + LeakyReLU(0.2), per-channel PReLU (SRVGGNetCompact), SiLU or SPAN's gated residual in one pass. The problem size
is a runtime argument: nothing is compiled or tuned per size.
"""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fastforks._core.kernels import cuda_device, current_stream, shared_library
from fastforks.kernels._gemm import tile
from fastforks.kernels.fvm_conv import launches

if TYPE_CHECKING:
    from collections.abc import Callable


class SrArgs(ctypes.Structure):
    """Epilogue arguments (`struct EpiArgs` in sr_conv.cu). Null pointers are 0."""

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


def _pixel_stride(t: torch.Tensor, device: torch.device) -> int:
    """The pixel stride of an fp16 NHWC view `[N, C, H, W]` with unit channel stride; ValueError otherwise."""
    n, c, h, w = t.shape
    sn, sc, sh, s = t.stride()
    if (
        t.device != device
        or t.dtype != torch.float16
        or sc != 1
        or s % 8
        or s < c
        or c % 8
        or min(n, c, h, w) < 1
        or (h > 1 and sh != w * s)
        or (n > 1 and sn != h * w * s)
        or t.data_ptr() % 16
    ):
        msg = "sr_conv: expected an fp16 NHWC channel slice (unit channel stride, pixel stride % 8, 16-byte aligned)"
        raise ValueError(msg)
    return s


def _check_weights(weight: torch.Tensor, bias: torch.Tensor, c: int, k: int, device: torch.device) -> None:
    if (
        weight.shape != (k, c, 3, 3)
        or not weight.is_contiguous(memory_format=torch.channels_last)
        or bias.shape != (k,)
        or not bias.is_contiguous()
        or weight.dtype != torch.float16
        or bias.dtype != torch.float16
        or weight.device != device
        or bias.device != device
        or (weight.data_ptr() | bias.data_ptr()) % 16
    ):
        msg = f"sr_conv: expected aligned fp16 weights [{k}, {c}, 3, 3] and bias [{k}] on {device}"
        raise ValueError(msg)


class SrConvs:
    """The loaded shared library.

    Attributes:
        tag: `name@build_id:target`.
        caps: Whether `conv` takes `caps` (builds before 0.5.2 do not).
    """

    def __init__(self, device: torch.device) -> None:
        """Load the library for `device`.

        Raises:
            KernelUnavailableError: No usable binary for this GPU / driver.
        """
        self.lib, self.tag = shared_library(Path(__file__).with_name("manifest.toml"), device)
        self.device = cuda_device(device)
        self.caps = hasattr(self.lib, "sr_conv_modes")
        self.lib.sr_conv3x3.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_longlong,
            ctypes.c_void_p,
            *[ctypes.c_int] * 5,
            ctypes.POINTER(SrArgs),
            ctypes.c_void_p,
        ]

    def bind_leaky(self, x: torch.Tensor, out: torch.Tensor) -> Callable[[torch.Tensor, torch.Tensor], None]:
        """Bind two fixed channel slices for repeated growth convolutions in one forward.

        Only the weight and bias change. Keep the views alive and get their pointers and the current stream at
        launch. Each call writes leaky_relu(conv(x) + bias, 0.2) into the disjoint output slice.
        """
        n, c, h, w = x.shape
        _, k, _, _ = out.shape
        if out.shape != (n, k, h, w):
            msg = "sr_conv: input and output batch and spatial dimensions must match"
            raise ValueError(msg)
        xs, ds = _pixel_stride(x, self.device), _pixel_stride(out, self.device)
        layout = (tile(n * h * w, k, c, self.device.index, taps=9), xs, n, h, w, k)

        def launch(weight: torch.Tensor, bias: torch.Tensor) -> None:
            _check_weights(weight, bias, c, k, self.device)
            e = SrArgs(0, 0.2, 0.0, bias.data_ptr(), out.data_ptr(), ds)
            self._launch(x, weight, e, layout)

        return launch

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
        caps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`out = leaky(conv(x) + bias, scale)` (`scale` 0: ReLU), PReLU (with `prelu`) or a residual epilogue.

        With `residual`: `o = scale (conv(x) + bias) + residual`, then `outer_scale o + outer` with `outer`; `copy`: a
        second destination of the result. `prelu`: `[K]` fp16 slopes. `silu`: SiLU instead of the leaky ReLU; `gate`:
        SPAN's gated residual `(v + gate) * (sigmoid(v) - 0.5)`, with `caps` (fp16, the K lower, then the K upper ones)
        for `v` held within them. fp32 up to the one rounding of the result.

        `x`, `out`, `residual`, `outer`: fp16 NHWC views (channel slices of packed buffers allowed) of one batch and
        size; `weight` `[K, C, 3, 3]` fp16 channels-last, `bias` `[K]` fp16. `out` must not overlap `x`; it may be
        `gate` itself (each element is read before it is written, by the same thread).

        Raises:
            ValueError: Unsupported layout or shape.
            RuntimeError: The kernel failed (a CUDA error).
        """
        n, c, h, w = x.shape
        _, k, _, _ = out.shape
        _check_weights(weight, bias, c, k, self.device)
        if (
            out.shape != (n, k, h, w)
            or (residual is not None and residual.shape != out.shape)
            or (outer is not None and (residual is None or outer.shape != out.shape))
            or (copy is not None and copy.shape != out.shape)
            or (prelu is not None and (prelu.shape != (k,) or prelu.dtype != x.dtype or prelu.device != self.device))
            or (prelu is not None and (not prelu.is_contiguous() or prelu.data_ptr() % 16))
            or sum((residual is not None, prelu is not None, silu, gate is not None)) > 1
            or (gate is not None and gate.shape != out.shape)
            or (caps is not None and (gate is None or not self.caps or caps.numel() != 2 * k or caps.dtype != x.dtype))
            or (caps is not None and (caps.device != self.device or caps.data_ptr() % 16))
        ):
            msg = f"sr_conv: unsupported conv {tuple(x.shape)} * {tuple(weight.shape)} -> {tuple(out.shape)}"
            raise ValueError(msg)
        e = SrArgs(0, scale, outer_scale, bias.data_ptr(), out.data_ptr(), _pixel_stride(out, self.device))
        if residual is not None:
            e.mode, e.r, e.rs = 1, residual.data_ptr(), _pixel_stride(residual, self.device)
            if outer is not None:
                e.r2, e.r2s = outer.data_ptr(), _pixel_stride(outer, self.device)
        if prelu is not None:
            e.mode, e.r = 2, prelu.data_ptr()
        if silu:
            e.mode = 3
        if gate is not None:
            e.mode, e.r, e.rs = 4, gate.data_ptr(), _pixel_stride(gate, self.device)
        if caps is not None:
            e.mode, e.r2 = 5, caps.data_ptr()
        if copy is not None:
            e.d2, e.d2s = copy.data_ptr(), _pixel_stride(copy, self.device)
        cfg = tile(n * h * w, k, c, self.device.index, taps=9)
        self._launch(x, weight, e, (cfg, _pixel_stride(x, self.device), n, h, w, k))
        return out

    def _launch(
        self, x: torch.Tensor, weight: torch.Tensor, e: SrArgs, layout: tuple[int, int, int, int, int, int]
    ) -> None:
        cfg, xs, n, h, w, k = layout
        if torch.cuda.current_device() != self.device.index:
            msg = f"sr_conv: expected current CUDA device {self.device}"
            raise RuntimeError(msg)
        for flag, channels, sums, taps in launches(x, weight, None, n * h * w, (1, 1), (1, 1)):
            conv = sums.data_ptr(), xs, None if taps is None else taps.data_ptr(), n, h, w, channels, k
            if rc := self.lib.sr_conv3x3(cfg | flag, *conv, ctypes.byref(e), current_stream()):
                msg = f"sr_conv: conv {tuple(x.shape)} * {tuple(weight.shape)} failed (code {rc})"
                raise RuntimeError(msg)


@functools.cache
def _load(device: torch.device) -> SrConvs:
    return SrConvs(device)


def load(device: torch.device) -> SrConvs:
    """Load the library for `device` (once per device).

    Raises:
        KernelUnavailableError: No usable binary for this GPU / driver.
    """
    return _load(cuda_device(device))
