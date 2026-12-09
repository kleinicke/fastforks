"""`dpt_fused`'s fp16 conv / GEMM / NHWC bilinear with replicate-padded outputs (`pad_conv.cu`).

Same kernels, tiles and tile rule as `dpt_fused` (bit-equal results); the epilogue can store its result, or the
`relu` of it, straight into a `[B, H + 2, W + 2, C]` map whose 1-pixel border replicates the edge, the input of a
`padding_mode="replicate"` 3x3 conv. That removes the pad / relu copy passes between such convs.

`conv(..., precise=True)` runs the fp32-accumulating tile configurations: bias, residual and activation (relu, relu6,
silu, hardswish, gelu) applied to the fp32 sum with one rounding to fp16, for precision-critical layers.
"""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path

import torch

from fastforks._core.kernels import cuda_device, current_stream, shared_library
from fastforks.kernels import dpt_fused
from fastforks.kernels.dpt_fused import ACT_NONE, ACT_RELU, EpiArgs

__all__ = ["ACT_NONE", "ACT_RELU", "PadConv", "load", "precise_cfg"]

_P = ctypes.c_void_p
_I = ctypes.c_int


class PadEpiArgs(ctypes.Structure):
    """`struct EpiArgs` in pad_conv.cu: dpt_fused's fields + the padded-output flags and grid.

    One flat struct, not a subclass of `EpiArgs`: ctypes starts subclass fields after the base's size rounded up to
    its 8-byte alignment (offset 104), while C packs `pad` right after `cout` (offset 100).
    """

    _fields_ = (*EpiArgs._fields_, ("pad", _I), ("ph", _I), ("pw", _I))


def _check_padded(t: torch.Tensor, shape: tuple[int, ...], what: str) -> None:
    if t.dtype != torch.float16 or not t.is_contiguous() or tuple(t.shape) != shape:
        msg = f"pad_conv: {what} must be a contiguous fp16 padded map {shape}, got {tuple(t.shape)} {t.dtype}"
        raise ValueError(msg)


def precise_cfg(k: int, r: int, s: int) -> int:
    """The fp32-accumulating conv tile configuration: 128x32 tiles for narrow (K <= 160) spatial convs, else 64x64.

    Fixed rule from the RTMW-X 1080p conv shapes (results/kgap_trt/rtmw_f32conv/shapes_ab.log, RTX 5060 Ti).
    """
    return 6 if r * s > 1 and k <= 160 else 7  # noqa: PLR2004 - measured crossover


class PadConv:
    """The loaded shared library; tile rules from the `dpt_fused` instance of the device.

    Padded maps are `[B, H + 2, W + 2, C]` NHWC fp16 with the replicated border of the `[B, H, W, C]` result.
    """

    def __init__(self, device: torch.device) -> None:
        """Load the library for `device`.

        Raises:
            KernelUnavailableError: No usable binary for this GPU / driver.
        """
        self.lib, self.tag = shared_library(Path(__file__).with_name("manifest.toml"), device)
        self.rules = dpt_fused.load(device)
        e = ctypes.POINTER(PadEpiArgs)
        lib = self.lib
        lib.pc_gemm.argtypes = [_I, _I, _I, _I, _P, _I, _P, e, _P]
        lib.pc_conv.argtypes = [_I, _P, _P, ctypes.POINTER(_I), e, _P]
        lib.pc_bilinear.argtypes = [_P, _I, _I, _I, _P, _I, _I, _I, ctypes.c_float, ctypes.c_float, _I, _I, _P]

    @staticmethod
    def _check(rc: int, what: str) -> None:
        if rc:
            reason = {1: "geometry / alignment not supported", -1: "unknown tile configuration"}.get(rc, "CUDA error")
            msg = f"pad_conv: {what} failed ({reason}, status {rc})"
            raise ValueError(msg)

    def conv(  # noqa: PLR0913 - the epilogue terms
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        padding: int | tuple[int, int] = 0,
        stride: int | tuple[int, int] = 1,
        act: int = ACT_NONE,
        res: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        padded: bool = False,
        y2: torch.Tensor | None = None,
        precise: bool = False,
    ) -> torch.Tensor:
        """`dpt_fused.conv` of NHWC fp16 `x` -> `[B, P, Q, K]`, or its padded map if `padded`.

        `y2` (optional): a padded `[B, P + 2, Q + 2, K]` map that also gets `relu(result)`. `precise`: fp32
        accumulation (`precise_cfg`); `out` may then be a row-strided view (a channel slice of an NHWC buffer).
        """
        if not x.is_contiguous() or x.dtype != torch.float16 or x.dim() != 4:  # noqa: PLR2004
            msg = f"pad_conv: conv input must be contiguous NHWC fp16, got {tuple(x.shape)} {x.dtype}"
            raise ValueError(msg)
        b, h, w_, c = x.shape
        k, r, s, c2 = w.shape
        if c2 != c or not w.is_contiguous() or w.dtype != torch.float16:
            msg = f"pad_conv: conv weight must be contiguous fp16 [K, R, S, {c}], got {tuple(w.shape)}"
            raise ValueError(msg)
        ph, pw = (padding, padding) if isinstance(padding, int) else padding
        sh, sw = (stride, stride) if isinstance(stride, int) else stride
        p, q = (h + 2 * ph - r) // sh + 1, (w_ + 2 * pw - s) // sw + 1
        m = b * p * q
        shape = (b, p + 2, q + 2, k) if padded else (b, p, q, k)
        y = out if out is not None else x.new_empty(shape)
        if padded:
            _check_padded(y, shape, "out")
        if y2 is not None:
            _check_padded(y2, (b, p + 2, q + 2, k), "y2")
        e = self._epi(m, k, y, bias, res, y2, act, padded=padded, grid=(p, q))
        g = (_I * 11)(b, h, w_, c, k, r, s, ph, pw, sh, sw)
        cfg = precise_cfg(k, r, s) if precise else self.rules.conv_cfg(m, k)
        rc = self.lib.pc_conv(cfg, x.data_ptr(), w.data_ptr(), g, e, current_stream())
        self._check(rc, f"conv {tuple(x.shape)} * {tuple(w.shape)}")
        return y

    def gemm(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        act: int = ACT_NONE,
        shuffle: tuple[int, int, int, int],
    ) -> torch.Tensor:
        """`dpt_fused.gemm(..., shuffle=(gh, gw, sh, sw))` written as the padded `[B, gh sh + 2, gw sw + 2, cout]`."""
        kk = x.shape[-1]
        m = x.numel() // kk
        n = w.shape[0]
        lda = dpt_fused._rows(x, m, kk, "x")  # noqa: SLF001 - the same validation
        if w.dtype != torch.float16 or not w.is_contiguous() or w.shape[1] != kk:
            msg = f"pad_conv: weight must be contiguous fp16 [N, {kk}], got {tuple(w.shape)}"
            raise ValueError(msg)
        gh, gw, sh, sw = shuffle
        cout = n // (sh * sw)
        y = x.new_empty((m // (gh * gw), gh * sh + 2, gw * sw + 2, cout))
        e = self._epi(m, n, y, bias, None, None, act, padded=True, grid=(gh * sh, gw * sw))
        e.ldy, e.sh, e.sw, e.gh, e.gw, e.cout = cout, sh, sw, gh, gw, cout
        cfg = self.rules.gemm_cfg(m, n, kk, act)
        self._check(self.lib.pc_gemm(cfg, m, n, kk, x.data_ptr(), lda, w.data_ptr(), e, current_stream()), "gemm")
        return y

    def _epi(  # noqa: PLR0913, PLR0917 - the epilogue terms
        self,
        m: int,
        n: int,
        y: torch.Tensor,
        bias: torch.Tensor | None,
        res: torch.Tensor | None,
        y2: torch.Tensor | None,
        act: int,
        *,
        padded: bool,
        grid: tuple[int, int],
    ) -> PadEpiArgs:
        if bias is not None and (bias.dtype != torch.float16 or not bias.is_contiguous() or bias.numel() != n):
            msg = f"pad_conv: bias must be contiguous fp16 [{n}]"
            raise ValueError(msg)
        e = PadEpiArgs()
        e.bias = None if bias is None else bias.data_ptr()
        if res is not None:
            e.res, e.lres = res.data_ptr(), dpt_fused._rows(res, m, n, "res")  # noqa: SLF001
        e.y, e.ldy = y.data_ptr(), n if padded else dpt_fused._rows(y, m, n, "out")  # noqa: SLF001
        if y2 is not None:
            e.y2, e.ldy2 = y2.data_ptr(), n
        e.act = act
        e.pad = int(padded) | (2 if y2 is not None else 0)
        e.ph, e.pw = grid
        return e

    def bilinear(self, x: torch.Tensor, size: tuple[int, int], *, align_corners: bool) -> torch.Tensor:
        """`dpt_fused.bilinear` written as the padded `[B, Hd + 2, Wd + 2, C]` map."""
        if not x.is_contiguous() or x.dtype != torch.float16:
            msg = "pad_conv: bilinear input must be contiguous NHWC fp16"
            raise ValueError(msg)
        b, hs, ws, c = x.shape
        hd, wd = size
        y = x.new_empty((b, hd + 2, wd + 2, c))
        f32 = torch.float32
        if align_corners:
            sh = (torch.tensor(hs - 1, dtype=f32) / (hd - 1)).item() if hd > 1 else 0.0
            sw = (torch.tensor(ws - 1, dtype=f32) / (wd - 1)).item() if wd > 1 else 0.0
        else:
            sh = (torch.tensor(hs, dtype=f32) / hd).item()
            sw = (torch.tensor(ws, dtype=f32) / wd).item()
        rc = self.lib.pc_bilinear(
            x.data_ptr(), b, hs, ws, y.data_ptr(), hd, wd, c, sh, sw, int(align_corners), 1, current_stream()
        )
        self._check(rc, "bilinear")
        return y


@functools.cache
def _load(device: torch.device) -> PadConv:
    return PadConv(device)


def load(device: torch.device) -> PadConv:
    """Load the library for `device` (once per device).

    Raises:
        KernelUnavailableError: No usable binary for this GPU / driver.
    """
    return _load(cuda_device(device))
