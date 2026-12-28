"""The convs of ConvGRUs with the gate math in their epilogue (`gru_conv.cu` on `fused_conv.h`).

Every tensor is fp16 and channels-last `[N, C, H, W]`; the states and gates may be channel slices of wider buffers, so
that a conv writes straight into the next one's input. The problem size is a runtime argument.
"""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fastforks._core.kernels import cuda_device, current_stream, shared_library
from fastforks.kernels._gemm import PLANES, pixel_stride, products, tile
from fastforks.kernels.fvm_conv import miopen_conv

if TYPE_CHECKING:
    from collections.abc import Sequence

_I, _P, _CL = ctypes.c_int, ctypes.c_void_p, torch.channels_last
# the row strides' names in `EpiArgs`
_STRIDE = {"ctx": "cs", "h": "hs", "z": "zs", "other": "os", "y": "ys", "y2": "y2s"}


class _EpiArgs(ctypes.Structure):
    """`struct EpiArgs` in gru_conv.cu."""

    _fields_ = (
        *((name, _I) for name in ("split", "cs", "hs", "zs", "os", "ys", "y2s")),
        *((name, _P) for name in ("ctx", "h", "other", "att", "z", "y", "y2")),
    )


class GruConv:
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
        self.lib.gru_conv.argtypes = [_I, _P, _P, _P, *[_I] * 9, ctypes.POINTER(_EpiArgs), _P]

    def gates(  # noqa: PLR0913 - the operands of the gates
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        h: torch.Tensor,
        z: torch.Tensor,
        rh: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        ctx: torch.Tensor | None = None,
        padding: Sequence[int] | None = None,
    ) -> None:
        """`z, r = sigmoid(conv(x, w) + bias + ctx)` and `rh = r * h`; `w`: the filters of z, then those of r.

        Raises:
            ValueError: The operands do not fit each other, or a buffer is not fp16 channels-last.
            RuntimeError: A CUDA error.
        """
        self._run(x, w, bias, padding, z.shape[1], ctx=ctx, h=h, z=z, y=rh)

    def state(  # noqa: PLR0913 - the operands of the update
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        h: torch.Tensor,
        z: torch.Tensor,
        outs: Sequence[torch.Tensor],
        *,
        bias: torch.Tensor | None = None,
        ctx: torch.Tensor | None = None,
        blend: tuple[torch.Tensor, torch.Tensor] | None = None,
        padding: Sequence[int] | None = None,
    ) -> None:
        """`h + z * (tanh(conv(x, w) + bias + ctx) - h)` into the one or two `outs`; `h` may be one of them.

        `blend = (other, att)`: `new + att * (other - new)` instead, with `att` `[N, 1, H, W]`.

        Raises:
            ValueError: As `gates`.
            RuntimeError: A CUDA error.
        """
        other, att = blend or (None, None)
        y2 = outs[1] if len(outs) > 1 else None
        self._run(x, w, bias, padding, 0, att, ctx=ctx, h=h, z=z, other=other, y=outs[0], y2=y2)

    def _run(  # noqa: PLR0913, PLR0917 - conv, bias and the epilogue's buffers
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None,
        padding: Sequence[int] | None,
        split: int,
        att: torch.Tensor | None = None,
        **buffers: torch.Tensor | None,
    ) -> None:
        (n, c, hh, ww), (k, wc, r, s) = x.shape, w.shape
        ph, pw = (r // 2, s // 2) if padding is None else padding
        p, q = hh + 2 * ph - r + 1, ww + 2 * pw - s + 1
        ok = (
            wc == c
            and split % 8 == 0
            and all(t.dtype == torch.half and t.is_contiguous(memory_format=_CL) for t in (x, w))
        )
        ok &= bias is None or (bias.dtype == torch.float32 and bias.shape == (k,) and bias.is_contiguous())
        ok &= att is None or (att.dtype == torch.half and att.shape == (n, 1, p, q) and att.is_contiguous())
        e = _EpiArgs(split=split, att=_ptr(att))
        for name, t in buffers.items():
            if t is None:
                continue
            channels = k if name == "ctx" or not split else split if name == "z" else k - split
            ld = pixel_stride(t)
            ok &= t.dtype == torch.half and t.shape == (n, channels, p, q) and t.data_ptr() % 16 == 0
            ok &= ld > 0 and ld % 8 == 0
            setattr(e, name, t.data_ptr())
            setattr(e, _STRIDE[name], ld)
        rc = 1
        if ok:
            cfg = tile(n * p * q, k, c, x.get_device(), taps=r * s)
            geometry = (n, hh, ww, c, k, r, s, ph, pw)
            if (sums := miopen_conv(x, w, (1, 1), (ph, pw))) is not None:
                cfg, weight = cfg | PLANES, None
            else:
                sums, weight, _ = products(x, w, None, n * p * q, (1, 1), (ph, pw))
            rc = self.lib.gru_conv(cfg, sums.data_ptr(), _ptr(weight), _ptr(bias), *geometry, e, current_stream())
        if rc:
            shapes = {name: tuple(t.shape) for name, t in ({"x": x, "w": w} | buffers).items() if t is not None}
            if rc == 1:
                msg = f"gru_conv: not fp16 channels-last buffers that fit each other: {shapes}"
                raise ValueError(msg)
            msg = f"gru_conv: {shapes}: status {rc}"
            raise RuntimeError(msg)


def _ptr(t: torch.Tensor | None) -> int | None:
    return None if t is None else t.data_ptr()


@functools.cache
def _load(device: torch.device) -> GruConv:
    return GruConv(device)


def load(device: torch.device) -> GruConv:
    """Load the library for `device` (once per device).

    Raises:
        KernelUnavailableError: No usable binary for this GPU / driver.
    """
    return _load(cuda_device(device))
