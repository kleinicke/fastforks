"""Fused fp16 GEMMs for ViT blocks with RoPE and SwiGLU / GEGLU epilogues (`vit_gemm.cu`; fp16 accumulation).

The `dpt_fused` GEMM (`(acc + bias) * scale + res`) plus epilogues that finish a DINOv3 block's packed GEMMs
in registers: `swiglu` (the gate / up GEMM writes `silu(gate) * up` directly; `geglu` with the exact GELU, the SD2
UNet's feed-forward), `gelu` (a Linear + exact GELU, the Swin MLP's fc1) and `rope` (the qkv GEMM writes q / k
already rotated, q also scaled). Both read weight rows in an interleaved order (`swiglu_rows`, `rope_rows`); the
results equal the separate `swiglu` and fastbb `rope_qk_h` kernels on the plain GEMM. A problem the kernels cannot
run raises `ValueError` (no fallback).
"""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path

import torch

from fastforks._core.kernels import cuda_device, current_stream, half_rate_fp32_acc, integrated_gemm_cfg, shared_library

_P = ctypes.c_void_p
_I = ctypes.c_int
_PLAIN, _SWIGLU, _ROPE, _GEGLU, _GELU = 0, 1, 2, 3, 4
_HEAD = 64  # fixed: the RoPE epilogue's head size


class EpiArgs(ctypes.Structure):
    """Epilogue arguments (`struct EpiArgs` in vit_gemm.cu)."""

    _fields_ = (
        ("bias", _P),
        ("scale", _P),
        ("res", _P),
        ("lres", _I),
        ("y", _P),
        ("ldy", _I),
        ("mode", _I),
        ("cs", _P),
        ("ntok", _I),
        ("npre", _I),
        ("cw", _I),
        ("qs", ctypes.c_float),
    )


def swiglu_rows(t: torch.Tensor) -> torch.Tensor:
    """Packed `[gate; up]` rows (`[2 H, ...]`) in `swiglu` epilogue order: 4 gate rows, then the same 4 up rows."""
    g, u = t.unflatten(0, (2, -1, 4)).unbind(0)
    return torch.stack((g, u), 1).flatten(0, 2).contiguous()


def rope_rows(t: torch.Tensor, width: int) -> torch.Tensor:
    """Packed `[q; k; v]` rows (`[3 width, ...]`) in the order of the `rope` epilogue.

    Per q / k head of 64 rows: dims 4 j .. 4 j + 3, then 32 + 4 j .. 32 + 4 j + 3, for j < 8; v unchanged.
    """
    qk, v = t[: 2 * width], t[2 * width :]
    lo, hi = qk.unflatten(0, (-1, 2, 8, 4)).unbind(1)
    return torch.cat((torch.stack((lo, hi), 2).flatten(0, 3), v)).contiguous()


def _rows(t: torch.Tensor, m: int, n: int, what: str) -> int:
    """Row stride of a `[m, n]` fp16 matrix with unit column stride (any leading shape flattened)."""
    if t.dtype != torch.float16 or t.stride(-1) != 1 or t.numel() != m * n:
        msg = f"vit_gemm: {what} must be fp16 [{m}, {n}] with contiguous rows, got {tuple(t.shape)} {t.dtype}"
        raise ValueError(msg)
    try:
        return t.view(m, n).stride(0)
    except RuntimeError:
        msg = f"vit_gemm: {what} rows are not evenly strided: {tuple(t.shape)} / {t.stride()}"
        raise ValueError(msg) from None


def _vector(t: torch.Tensor | None, dtype: torch.dtype, n: int, what: str) -> int | None:
    if t is None:
        return None
    if t.dtype != dtype or not t.is_contiguous() or t.numel() != n:
        msg = f"vit_gemm: {what} must be contiguous {dtype} [{n}]"
        raise ValueError(msg)
    return t.data_ptr()


class VitGemm:
    """The loaded shared library.

    Attributes:
        tag: `name@build_id:target`.
        sms: Number of SMs of the device (tile rule).
        integrated: A Jetson-class GPU (`integrated_gemm_cfg`).
        full_rate: The card runs fp32-accumulate tensor-core math at full rate (datacenter / pro cards, not GeForce).
    """

    def __init__(self, device: torch.device) -> None:
        """Load the library for `device`.

        Raises:
            KernelUnavailableError: No usable binary for this GPU / driver.
        """
        self.lib, self.tag = shared_library(Path(__file__).with_name("manifest.toml"), device)
        props = torch.cuda.get_device_properties(device)
        self.sms = props.multi_processor_count
        self.integrated = bool(props.is_integrated)
        self.full_rate = not half_rate_fp32_acc(device)
        self.lib.vit_gemm.argtypes = [_I, _I, _I, _I, _P, _I, _P, ctypes.POINTER(EpiArgs), _P]

    def gemm_cfg(self, m: int, n: int, k: int) -> int:
        """Fixed tile rule (as `DptFused.gemm_cfg`).

        On full-rate cards 128x256 for deep (K >= 1024) GEMMs of >= 4 waves of such tiles, else 128x128 for >= 2
        waves, else narrower.
        """

        def tiles(tm: int, tn: int) -> int:
            return -(-m // tm) * -(-n // tn)

        if self.integrated:
            return integrated_gemm_cfg(m, n, k, self.sms)
        if self.full_rate and k >= 1024 and tiles(128, 256) >= 4 * self.sms:  # noqa: PLR2004
            return 4
        if tiles(128, 128) >= 2 * self.sms:
            return 0
        return 2 if tiles(128, 64) >= self.sms else 3

    def gemm(  # noqa: PLR0913 - the epilogue terms
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        scale: torch.Tensor | None = None,
        res: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        swiglu: bool = False,
        geglu: bool = False,
        gelu: bool = False,
        rope: tuple[torch.Tensor, int, int, float] | None = None,
    ) -> torch.Tensor:
        """`epilogue(x @ w^T)` for x `[..., K]` (rows contiguous) and w `[N, K]` (contiguous), fp16.

        `gelu`: the exact GELU of the result (a Linear and `nn.GELU`, no residual). `swiglu`: w (and bias) in
        `swiglu_rows` order; the result is `[..., N / 2]`. `geglu`: the same with the exact
        GELU (`[gate; up]` rows, GEGLU's `proj` halves swapped). `rope = (cs, tokens, prefix,
        q_scale)`: w (and bias) in `rope_rows` order for q | k | v of width N / 3; x rows are sequences of `tokens`
        tokens whose first `prefix` are not rotated; cs is fp32 `[tokens - prefix, 2, 32]` (cos | sin). `out`
        (optional, may alias `res`) gets the result.
        """
        k = x.shape[-1]
        m = x.numel() // k
        n = w.shape[0]
        lda = _rows(x, m, k, "x")
        if w.dtype != torch.float16 or not w.is_contiguous() or w.shape[1] != k:
            msg = f"vit_gemm: weight must be contiguous fp16 [N, {k}], got {tuple(w.shape)}"
            raise ValueError(msg)
        glu = swiglu or geglu
        ny = n // 2 if glu else n
        y = out if out is not None else x.new_empty((*x.shape[:-1], ny))
        e = EpiArgs(
            _vector(bias, torch.float16, n, "bias"),
            _vector(scale, torch.float32, n, "scale"),
            None if res is None else res.data_ptr(),
            0 if res is None else _rows(res, m, n, "res"),
            y.data_ptr(),
            _rows(y, m, ny, "out"),
            _SWIGLU if swiglu else _GEGLU if geglu else _GELU if gelu else _PLAIN,
        )
        if rope is not None:
            cs, tokens, prefix, qs = rope
            if cs.dtype != torch.float32 or not cs.is_contiguous() or cs.shape[1:] != (2, _HEAD // 2):
                msg = "vit_gemm: the RoPE table must be contiguous fp32 [tokens - prefix, 2, 32]"
                raise ValueError(msg)
            if m % tokens or cs.shape[0] != tokens - prefix or n % 3:
                msg = f"vit_gemm: RoPE needs {m} rows of {tokens}-token sequences and a q | k | v weight"
                raise ValueError(msg)
            e.mode, e.cs, e.ntok, e.npre, e.cw, e.qs = _ROPE, cs.data_ptr(), tokens, prefix, n // 3, qs
        rc = self.lib.vit_gemm(self.gemm_cfg(m, n, k), m, n, k, x.data_ptr(), lda, w.data_ptr(), e, current_stream())
        if rc:
            reason = {1: "geometry / alignment not supported", -1: "unknown tile configuration"}.get(rc, "CUDA error")
            msg = f"vit_gemm: gemm failed ({reason}, status {rc})"
            raise ValueError(msg)
        return y


@functools.cache
def _load(device: torch.device) -> VitGemm:
    return VitGemm(device)


def load(device: torch.device) -> VitGemm:
    """Load the library for `device` (once per device).

    Raises:
        KernelUnavailableError: No usable binary for this GPU / driver.
    """
    return _load(cuda_device(device))
