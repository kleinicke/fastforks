"""Fused CUTLASS convolutions: conv + bias (+ residual) + LeakyReLU(0.2) or ReLU, with dilation (`hitnet_conv.cu`).

Accumulation is fp16 or fp32. The problem size is a runtime argument (nothing is compiled or tuned per input size).
"""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.kernels import cuda_device, current_stream, shared_library

if TYPE_CHECKING:
    from torch import nn

ACT_NONE = 0
ACT_RELU = 1
ACT_LEAKY = 7  # LeakyReLU(0.2)
_MAX_BYTES = 1 << 31  # CUTLASS implicit GEMM: every tensor < 2 GiB (`can_implement`)
_ACC32 = 1000  # fixed: hitnet_conv.cu `ACC32`, a tile config's fp32-accumulating twin


class HitnetConv:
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
        self._sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.lib.hitnet_conv.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            *[ctypes.c_int] * 13,
            *[ctypes.c_void_p] * 3,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        acts = getattr(self.lib, "hitnet_conv_acts", None)  # older builds: none and LeakyReLU only
        self.acts = acts() if acts is not None else 1 << ACT_NONE | 1 << ACT_LEAKY
        accs = getattr(self.lib, "hitnet_conv_accs", None)  # older builds: fp16 accumulation only
        self.acc32 = bool(accs() & 2) if accs is not None else False

    def conv(  # noqa: PLR0913, PLR0917 - the kernel's argument list
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor,
        res: torch.Tensor | None,
        y: torch.Tensor,
        padding: tuple[int, int],
        stride: tuple[int, int],
        dilation: tuple[int, int],
        act: int,
        *,
        acc32: bool = False,
    ) -> None:
        """Run `y = act(conv(x, w) + bias (+ res))`; `acc32`: accumulate in fp32 (default fp16).

        `x` is channels-last fp16 `[N, C, H, W]`, `w` `[K, C, R, S]` (channels-last), `res` / `y` `[N, K, P, Q]`
        (channels-last); C and K must be multiples of 8. A batch whose `x` or `y` is >= 2 GiB runs one image per call.

        Raises:
            RuntimeError: The tensors are not laid out as above, the kernel does not support the geometry, or it
                failed (a CUDA error).
        """
        n, c, h, wd = x.shape
        k, _, r, s = w.shape
        cl = torch.channels_last
        tensors = (x, w, y) if res is None else (x, w, y, res)
        if (
            c % 8
            or k % 8
            or w.shape[1] != c
            or bias.shape != (k,)
            or y.shape[:2] != (n, k)
            or (res is not None and res.shape != y.shape)
            or not all(t.dtype == torch.float16 and t.is_contiguous(memory_format=cl) for t in tensors)
            or bias.dtype != torch.float16
            or not bias.is_contiguous()
        ):
            msg = f"hitnet_conv: needs channels-last fp16 with 8 | C, K; got {tuple(x.shape)} * {tuple(w.shape)}"
            raise RuntimeError(msg)
        if not self.acts >> act & 1:
            msg = f"hitnet_conv: activation {act} is not in this build ({self.tag}); rebuild the library"
            raise RuntimeError(msg)
        if acc32 and not self.acc32:
            msg = f"hitnet_conv: fp32 accumulation is not in this build ({self.tag}); rebuild the library"
            raise RuntimeError(msg)
        if max(t.numel() for t in (x, y)) * 2 >= _MAX_BYTES:
            if n == 1:
                msg = (
                    f"hitnet_conv: {tuple(x.shape)} * {tuple(w.shape)} exceeds the kernel's 2 GiB per-tensor limit "
                    "(CUTLASS 32-bit offsets); use a smaller input"
                )
                raise RuntimeError(msg)
            for i in range(n):  # one image per call (each tensor < 2 GiB)
                res_i = None if res is None else res[i : i + 1]
                self.conv(x[i : i + 1], w, bias, res_i, y[i : i + 1], padding, stride, dilation, act, acc32=acc32)
            return
        cfg = self._cfg(n * y.shape[2] * y.shape[3], k) if max(dilation) > 1 or acc32 else -1
        cfg += _ACC32 if acc32 else 0
        rc = self.lib.hitnet_conv(
            cfg, x.data_ptr(), w.data_ptr(), n, h, wd, c, k, r, s, *padding, *stride, *dilation,
            bias.data_ptr(), 0 if res is None else res.data_ptr(), y.data_ptr(), act, current_stream(),
        )  # fmt: skip
        if rc:
            msg = f"hitnet_conv: {tuple(x.shape)} * {tuple(w.shape)} (dilation {dilation}) failed with code {rc}"
            raise RuntimeError(msg)

    def _cfg(self, m: int, k: int) -> int:
        """The library's fixed tile rule (`pick`) without its switch to the analytic iterator for dilated convs.

        The optimized iterator handles dilation too, bit-equal and 1.2-2x faster (results/kgap_trt/aanet_leaky).
        """

        def tiles(tm: int, tn: int) -> int:
            return -(-m // tm) * -(-k // tn)

        for tn, cfg in ((32, 13), (64, 9)):  # 128 x tn tiles
            if k <= tn:
                return cfg if tiles(128, tn) >= self._sms else 2
        return 8 if tiles(128, 128) >= self._sms else (7 if tiles(64, 128) >= self._sms else 2)


class FusedConv:
    """A convolution on `hitnet_conv`: fp16 weights (output channels zero-padded to a multiple of 8) and bias."""

    def __init__(self, conv: nn.Conv2d, lib: HitnetConv, *, out: int | None = None, acc32: bool = False) -> None:
        """Take the weights of `conv` (of its first `out` output channels); `acc32`: accumulate in fp32.

        Raises:
            RuntimeError: `conv` has no bias or a channel count the kernel cannot take (C % 8 != 0).
        """
        if conv.bias is None or conv.in_channels % 8:
            msg = f"hitnet_conv: needs a biased convolution with 8 | C, got {conv}"
            raise RuntimeError(msg)
        w, b = conv.weight.detach()[:out], conv.bias.detach()[:out]
        self.k = w.shape[0]
        kp = -(-self.k // 8) * 8
        if kp != self.k:
            w = torch.cat((w, w.new_zeros(kp - self.k, *w.shape[1:])), 0)
            b = torch.cat((b, b.new_zeros(kp - self.k)), 0)
        self.w = w.half().contiguous(memory_format=torch.channels_last)
        self.b = b.half().contiguous()
        self.lib = lib
        self.acc32 = acc32
        self.padding: tuple[int, int] = conv.padding  # ty: ignore[invalid-assignment] - an int pair for these layers
        self.stride: tuple[int, int] = conv.stride  # ty: ignore[invalid-assignment]
        self.dilation: tuple[int, int] = conv.dilation  # ty: ignore[invalid-assignment]

    def __call__(
        self,
        x: torch.Tensor,
        *,
        act: int = ACT_LEAKY,
        res: torch.Tensor | None = None,
        padding: tuple[int, int] | None = None,
        stride: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """`act(conv(x) + res)` (`ACT_LEAKY`, `ACT_RELU` or `ACT_NONE`), float16, channels-last."""
        pad = self.padding if padding is None else padding
        st = self.stride if stride is None else stride
        x = x.half().contiguous(memory_format=torch.channels_last)
        if self.acc32 and not self.lib.acc32:
            # Older HITNet builds have no FP32 accumulator. Use the cuDNN path
            # with FP16 operands, preserving the padded channels and activation.
            y = F.conv2d(x, self.w, self.b, st, pad, self.dilation)
            if res is not None:
                y.add_(res.half())
            if act == ACT_LEAKY:
                F.leaky_relu(y, 0.2, inplace=True)
            elif act == ACT_RELU:
                y.relu_()
            elif act != ACT_NONE:
                msg = f"hitnet_conv: unsupported activation {act}"
                raise ValueError(msg)
            return y[:, : self.k]
        n, _, h, wd = x.shape
        r, s = self.w.shape[2:]
        p = (h + 2 * pad[0] - self.dilation[0] * (r - 1) - 1) // st[0] + 1
        q = (wd + 2 * pad[1] - self.dilation[1] * (s - 1) - 1) // st[1] + 1
        y = torch.empty(
            n, self.w.shape[0], p, q, device=x.device, dtype=torch.float16, memory_format=torch.channels_last
        )
        rr = None if res is None else res.half().contiguous(memory_format=torch.channels_last)
        self.lib.conv(x, self.w, self.b, rr, y, pad, st, self.dilation, act, acc32=self.acc32)
        return y if self.k == y.shape[1] else y[:, : self.k]


@functools.cache
def _load(device: torch.device) -> HitnetConv:
    return HitnetConv(device)


def load(device: torch.device) -> HitnetConv:
    """Load the library for `device` (once per device).

    Raises:
        KernelUnavailableError: No usable binary for this GPU / driver.
    """
    return _load(cuda_device(device))
