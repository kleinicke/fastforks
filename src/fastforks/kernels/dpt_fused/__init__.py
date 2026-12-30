"""Fused fp16 GEMMs / convolutions for DINOv2 ViT + DPT head networks (`dpt_fused.cu`).

GEMM and convolution (`fused_conv.h`) with the epilogue `act((acc + bias) * scale + res + res2)`, an optional second
`relu` output and a deconvolution pixel shuffle, plus the bicubic patch input, NHWC bilinear and output tail kernels.
Conv, deconvolution and bilinear can store into a padded map: `[B, H + 2, W + 2, C]` whose 1-pixel border replicates the
edge of the result, the input of a `padding_mode="replicate"` 3x3 conv. The problem size is a runtime argument; one the
kernels cannot run raises `ValueError` (no fallback).
"""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path

import torch

from fastforks._core.kernels import cuda_device, current_stream, shared_library
from fastforks.kernels._gemm import ACC32, bulk_rows, columns, products, row_stride, strips, tile
from fastforks.kernels.fvm_conv import launches

_ACT = {"none": 0, "relu": 1, "gelu": 5, "leaky": 8}
_P = ctypes.c_void_p
_I = ctypes.c_int


class EpiArgs(ctypes.Structure):
    """Epilogue arguments (`struct EpiArgs` in dpt_fused.cu)."""

    _fields_ = (
        ("bias", _P),
        ("scale", _P),
        ("res", _P),
        ("lres", _I),
        ("res2", _P),
        ("lres2", _I),
        ("y", _P),
        ("ldy", _I),
        ("y2", _P),
        ("ldy2", _I),
        ("act", _I),
        ("sh", _I),
        ("sw", _I),
        ("gh", _I),
        ("gw", _I),
        ("cout", _I),
        ("ph", _I),
        ("pw", _I),
    )


def shuffle_weights(
    layer: torch.nn.ConvTranspose2d, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Pack a non-overlapping transposed convolution for `DptFused.gemm(..., shuffle=...)`.

    Return fp16 projection rows in (offset y, offset x, output channel) order, repeated bias and scale.
    """
    s = layer.stride[0]
    if (
        layer.kernel_size != (s, s)
        or layer.stride != (s, s)
        or layer.padding != (0, 0)
        or layer.output_padding != (0, 0)
        or layer.dilation != (1, 1)
        or layer.groups != 1
    ):
        msg = f"dpt_fused: expected a square kernel == stride without padding, dilation or groups, got {layer}"
        raise ValueError(msg)
    w = layer.weight.detach().half()
    rows = w.permute(2, 3, 1, 0).reshape(s * s * w.shape[1], w.shape[0]).contiguous().to(device)
    bias = layer.bias.detach().half().repeat(s * s).to(device) if layer.bias is not None else None
    return rows, bias, s


def resize_scale(src: int, dst: int, *, align_corners: bool) -> float:
    """Source pixels per output pixel. The CUDA library takes c_float, rounding once at the ABI boundary."""
    if align_corners:
        return (src - 1) / (dst - 1) if dst > 1 else 0.0
    return src / dst


def _ptr(t: torch.Tensor | None) -> int | None:
    return None if t is None else t.data_ptr()


class DptFused:
    """The loaded shared library.

    Attributes:
        tag: `name@build_id:target`.
        integrated: A Jetson-class GPU sharing the host's memory.
    """

    def __init__(self, device: torch.device) -> None:
        """Load the library for `device`.

        Raises:
            KernelUnavailableError: No usable binary for this GPU / driver.
        """
        self.lib, self.tag = shared_library(Path(__file__).with_name("manifest.toml"), device)
        self.integrated = bool(torch.cuda.get_device_properties(device).is_integrated)
        e = ctypes.POINTER(EpiArgs)
        lib = self.lib
        lib.dpt_gemm.argtypes = [_I, _I, _I, _I, _P, _I, _P, e, _P]
        lib.dpt_conv.argtypes = [_I, _P, _P, ctypes.POINTER(_I), e, _P]
        lib.dpt_patches.argtypes = [_P, _I, _I, _I, _I, _I, ctypes.c_float, ctypes.c_float, _I, _I, _P, _P, _P]
        lib.dpt_bilinear.argtypes = [_P, _I, _I, _I, _P, _I, _I, _I, ctypes.c_float, ctypes.c_float, _I, _I, _P]
        lib.dpt_head_dot.argtypes = [_P, ctypes.c_longlong, _I, _P, ctypes.c_float, _P, _P]

    @staticmethod
    def _check(rc: int, what: str) -> None:
        if rc:
            reason = {1: "geometry / alignment not supported", -1: "unknown tile configuration"}.get(rc, "CUDA error")
            msg = f"dpt_fused: {what} failed ({reason}, status {rc})"
            raise ValueError(msg)

    def _epi(  # noqa: PLR0913, PLR0917 - the epilogue terms
        self,
        m: int,
        n: int,
        y: torch.Tensor | None,
        bias: torch.Tensor | None,
        scale: torch.Tensor | None,
        res: torch.Tensor | None,
        res2: torch.Tensor | None,
        y2: torch.Tensor | None,
        act: str,
    ) -> EpiArgs:
        if bias is not None and (bias.dtype != torch.float16 or not bias.is_contiguous() or bias.numel() != n):
            msg = f"dpt_fused: bias must be contiguous fp16 [{n}]"
            raise ValueError(msg)
        if scale is not None and (scale.dtype != torch.float32 or not scale.is_contiguous() or scale.numel() != n):
            msg = f"dpt_fused: scale must be contiguous fp32 [{n}]"
            raise ValueError(msg)
        return EpiArgs(
            _ptr(bias),
            _ptr(scale),
            _ptr(res),
            0 if res is None else row_stride(res, m, n, "res", "dpt_fused"),
            _ptr(res2),
            0 if res2 is None else row_stride(res2, m, n, "res2", "dpt_fused"),
            _ptr(y),
            0 if y is None else row_stride(y, m, n, "out", "dpt_fused"),
            _ptr(y2),
            0 if y2 is None else row_stride(y2, m, n, "y2", "dpt_fused"),
            _ACT[act],  # ctypes zero-initializes the remaining shuffle fields
        )

    def gemm(  # noqa: PLR0913 - the epilogue terms
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        act: str = "none",
        scale: torch.Tensor | None = None,
        res: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        shuffle: tuple[int, int, int, int] | None = None,
        padded: bool = False,
        image: bool = False,
    ) -> torch.Tensor:
        """`epilogue(x @ w^T)` for x `[..., K]` (rows contiguous) and w `[N, K]` (contiguous), fp16.

        `out` (optional, may alias `res`) gets the result, else a new `[..., N]` tensor. `shuffle = (gh, gw, sh, sw)`:
        x rows are a `[B, gh, gw]` grid and N = sh * sw * cout; the result is the NHWC `[B, gh * sh, gw * sw, cout]`
        image of the kernel == stride deconvolution, `padded`: as a padded map. `image`: x are patches of an image,
        summed in fp32 on every card, like the first convs (`_gemm.tile`).
        """
        k = x.shape[-1]
        m = x.numel() // k
        n = w.shape[0]
        lda = row_stride(x, m, k, "x", "dpt_fused")
        if w.dtype != torch.float16 or not w.is_contiguous() or w.shape[1] != k:
            msg = f"dpt_fused: weight must be contiguous fp16 [N, {k}], got {tuple(w.shape)}"
            raise ValueError(msg)
        if shuffle is None and (h := bulk_rows(m, n, k, x.get_device())) < m:
            y = out if out is not None else x.new_empty((*x.shape[:-1], n))
            rows, to, more = x.view(m, k), y.view(m, n), None if res is None else res.view(m, n)
            for at in (slice(h), slice(h, m)):
                r = None if more is None else more[at]
                self.gemm(rows[at], w, bias, act=act, scale=scale, res=r, out=to[at], image=image)
            return y
        cfg = tile(m, n, k, x.get_device()) | ACC32 * image
        plain = scale is res is out is shuffle is None and act == "none"
        x, weight, bias = products(x, w, bias, m, plain=plain)
        if weight is None and plain:
            return x
        if shuffle is None:
            y = out if out is not None else x.new_empty((*x.shape[:-1], n))
            e = self._epi(m, n, y, bias, scale, res, None, None, act)
        else:
            gh, gw, sh, sw = shuffle
            cout = n // (sh * sw)
            b = m // (gh * gw)
            size = (gh * sh, gw * sw)
            y = out if out is not None else x.new_empty((b, size[0] + 2 * padded, size[1] + 2 * padded, cout))
            whole = m == b * gh * gw and y.numel() == b * (size[0] + 2 * padded) * (size[1] + 2 * padded) * cout
            if not (whole and y.is_contiguous()):
                msg = f"dpt_fused: shuffle needs whole {gh} x {gw} grids and a contiguous NHWC output"
                raise ValueError(msg)
            e = self._epi(m, n, None, bias, scale, None, None, None, act)
            e.y, e.ph, e.pw = y.data_ptr(), size[0] * padded, size[1] * padded
            e.ldy, e.sh, e.sw, e.gh, e.gw, e.cout = cout, sh, sw, gh, gw, cout
        step = n if shuffle else columns(m, n, k, x.get_device())
        for some, part in strips(e, weight, n, step):
            self._check(self.lib.dpt_gemm(cfg, m, some, k, x.data_ptr(), lda, part, e, current_stream()), "gemm")
        return y

    def conv(  # noqa: PLR0913 - the epilogue terms
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        padding: int = 0,
        stride: int = 1,
        act: str = "none",
        res: torch.Tensor | None = None,
        res2: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        y2: torch.Tensor | None = None,
        padded: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Convolution of a contiguous NHWC fp16 `x` `[B, H, W, C]` with w `[K, R, S, C]` -> NHWC `[B, P, Q, K]`.

        `y2` (optional, same shape as the result) also gets `relu(result)`; `padded` instead: a padded map of that.
        With `padded` alone (no `out`) only that map is written, and returned.
        """
        if not x.is_contiguous() or x.dtype != torch.float16 or x.dim() != 4:  # noqa: PLR2004
            msg = f"dpt_fused: conv input must be contiguous NHWC fp16, got {tuple(x.shape)} {x.dtype}"
            raise ValueError(msg)
        b, h, w_, c = x.shape
        k, r, s, c2 = w.shape
        if c2 != c or not w.is_contiguous() or w.dtype != torch.float16:
            msg = f"dpt_fused: conv weight must be contiguous fp16 [K, R, S, {c}], got {tuple(w.shape)}"
            raise ValueError(msg)
        p = (h + 2 * padding - r) // stride + 1
        q = (w_ + 2 * padding - s) // stride + 1
        y = x.new_empty((b, p, q, k)) if out is None and padded is None else out
        m = b * p * q
        e = self._epi(m, k, y, bias, None, res, res2, y2, act)
        if padded is not None:
            if (
                y2 is not None
                or padded.shape != (b, p + 2, q + 2, k)
                or not padded.is_contiguous()
                or padded.dtype != torch.float16
            ):
                msg = f"dpt_fused: padded must be contiguous fp16 {(b, p + 2, q + 2, k)}, without y2"
                raise ValueError(msg)
            e.y2, e.ldy2, e.ph, e.pw = padded.data_ptr(), k, p, q
        cfg = tile(m, k, c, x.get_device(), taps=r * s)
        nchw = x.permute(0, 3, 1, 2), w.permute(0, 3, 1, 2)
        for flag, channels, sums, weight in launches(*nchw, bias, m, (stride, stride), (padding, padding)):
            g = (_I * 11)(b, h, w_, channels, k, r, s, padding, padding, stride, stride)
            if rc := self.lib.dpt_conv(cfg | flag, sums.data_ptr(), _ptr(weight), g, e, current_stream()):
                self._check(rc, f"conv {tuple(x.shape)} * {tuple(w.shape)}")
        result = padded if y is None else y
        assert result is not None  # noqa: S101 - one of the two is written
        return result

    def patches(  # noqa: PLR0913, PLR0917 - geometry + normalisation
        self,
        image: torch.Tensor,
        size: tuple[int, int],
        patch: int,
        kp: int,
        mean: tuple[float, ...],
        std: tuple[float, ...],
    ) -> torch.Tensor:
        """Bicubic resize of float `[B, 3, H, W]` to `size`, normalise, as fp16 patch rows `[B, gh * gw, kp]`."""
        image = image.float().contiguous()
        b, _, hh, ww = image.shape
        h, w = size
        out = torch.empty((b, (h // patch) * (w // patch), kp), device=image.device, dtype=torch.float16)
        ms = (ctypes.c_float * 6)(*mean, *std)
        scy, scx = hh / h, ww / w  # ctypes rounds both scale arguments to float32
        rc = self.lib.dpt_patches(
            image.data_ptr(), b, hh, ww, h, w, scy, scx, patch, kp, ms, out.data_ptr(), current_stream()
        )
        self._check(rc, "patches")
        return out

    def bilinear(
        self, x: torch.Tensor, size: tuple[int, int], *, align_corners: bool, padded: bool = False
    ) -> torch.Tensor:
        """`F.interpolate(mode="bilinear")` of a contiguous NHWC fp16 `[B, H, W, C]`; `padded`: as a padded map."""
        if not x.is_contiguous() or x.dtype != torch.float16:
            msg = "dpt_fused: bilinear input must be contiguous NHWC fp16"
            raise ValueError(msg)
        b, hs, ws, c = x.shape
        hd, wd = size
        y = x.new_empty((b, hd + 2 * padded, wd + 2 * padded, c))
        sh = resize_scale(hs, hd, align_corners=align_corners)
        sw = resize_scale(ws, wd, align_corners=align_corners)
        rc = self.lib.dpt_bilinear(
            x.data_ptr(), b, hs, ws, y.data_ptr(), hd, wd, c, sh, sw, int(align_corners), int(padded), current_stream()
        )
        self._check(rc, "bilinear")
        return y

    def head_dot(self, x: torch.Tensor, w: torch.Tensor, b: float) -> torch.Tensor:
        """`relu(x @ w + b)` in fp32 for a contiguous NHWC fp16 `[B, H, W, C]` and fp32 `w` `[C]` -> `[B, H, W]`."""
        if not x.is_contiguous() or x.dtype != torch.float16 or w.dtype != torch.float32 or w.numel() != x.shape[-1]:
            msg = "dpt_fused: head_dot needs contiguous NHWC fp16 x and fp32 w [C]"
            raise ValueError(msg)
        out = torch.empty(x.shape[:-1], device=x.device, dtype=torch.float32)
        rc = self.lib.dpt_head_dot(
            x.data_ptr(), out.numel(), x.shape[-1], w.data_ptr(), b, out.data_ptr(), current_stream()
        )
        self._check(rc, "head_dot")
        return out


@functools.cache
def _load(device: torch.device) -> DptFused:
    return DptFused(device)


def load(device: torch.device) -> DptFused:
    """Load the library for `device` (once per device).

    Raises:
        KernelUnavailableError: No usable binary for this GPU / driver.
    """
    return _load(cuda_device(device))
