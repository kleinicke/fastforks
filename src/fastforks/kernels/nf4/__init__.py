"""NF4 linear kernels (`nf4.cu`): bitsandbytes 4-bit NormalFloat -> bf16 dequantization and LoRA epilogues.

`dequant` writes `(code[nibble] * absmax).to(bfloat16)` for every packed weight straight from the uint8 codes,
instead of the portable unpack / gather / multiply / cast chain, so a 20B-parameter NF4 transformer streams its
weights at memory speed. The LoRA epilogues (`lora_*`) sum the bf16 GEMM output and the bf16 LoRA term in fp32 and
consume the sum in the same pass (fp32 out, bf16 out, tanh-GELU to bf16, gate + residual in place); `mod_bf16` is the
block's modulation (`x * scale + shift` to bf16). All are bit-equal to the PyTorch chains they replace. The `*_half`
kernels are the same steps on fp16 tensors that hold a multiple of the value. Used by
`fastforks.depth.models.marigold_v2` (kernels mode).
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core import kernels
from fastforks._core.kernels import cubin_library

# p: pointer, l: int64 (must match the extern "C" kernels in nf4.cu)
SIGNATURES = {
    "nf4_dequant": "ppppl",
    "nf4_lora_f32": "pppl",
    "nf4_lora_bf16": "pppl",
    "nf4_lora_gelu_bf16": "pppl",
    "nf4_lora_gate_res": "ppppll",
    "nf4_mod_bf16": "ppppll",
    "nf4_rms_rope_bf16": "pppppliil",
    "nf4_lora_rms_rope128": "ppppplil",
    "nf4_dequant_half": "ppppl",
    "nf4_mod_half": "ppppfll",
    "nf4_gelu_half": "pffl",
    "nf4_gate_res_half": "pppfll",
    "nf4_rms_rope128_half": "ppppflil",
}
_WORD = 8  # bytes per 64-bit word (16 codes)
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def dequant(q: torch.Tensor, absmax: torch.Tensor, code: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Fill `out` (bf16 or fp16, `2 * q.numel()`) from `q` (uint8 packed codes), `absmax` (bf16, per 64), `code`.

    All on one CUDA device; `q` contiguous with a size divisible by 8, `code` fp32 `[16]`.
    """
    lib = load(q.device)
    if out.dtype == torch.float16:
        n = q.numel() // 4
        lib.launch("nf4_dequant_half", *kernels.linear(n), q, absmax, code, out, n)
        return out
    n = q.numel() // _WORD
    lib.launch("nf4_dequant", *kernels.linear(n), q, absmax, code, out, n)
    return out


def _n8(*ts: torch.Tensor) -> int:
    n = ts[0].numel()
    if n % 8 or any(not t.is_contiguous() or t.numel() != n for t in ts):
        msg = "nf4 epilogues need contiguous tensors of one size, a multiple of 8 elements"
        raise ValueError(msg)
    return n // 8


def _vec(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if v.numel() != x.shape[-1] or not v.is_contiguous() or v.dtype != torch.bfloat16:
        msg = "per-column vectors must be contiguous bf16 as long as the last dim"
        raise ValueError(msg)
    return v


def mod_half(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, s: float) -> torch.Tensor:
    """`((x * scale + shift) * s).half()` (`x` fp32, `scale` / `shift` bf16 over the last dim)."""
    n8 = _n8(x)
    out = torch.empty_like(x, dtype=torch.float16)
    _run("nf4_mod_half", n8, x, _vec(scale, x), _vec(shift, x), out, s, n8, x.shape[-1] // 8)
    return out


def gelu_half_(y: torch.Tensor, s: float) -> torch.Tensor:
    """`y = s * F.gelu(y / s, approximate="tanh")` in place (fp16)."""
    n8 = _n8(y)
    _run("nf4_gelu_half", n8, y, s, 1 / s, n8)
    return y


def gate_res_half(y: torch.Tensor, gate: torch.Tensor, res: torch.Tensor, s: float) -> torch.Tensor:
    """`res += y / s * gate` in place (`y` fp16, `res` fp32, `gate` bf16 over the last dim)."""
    n8 = _n8(y, res)
    _run("nf4_gate_res_half", n8, y, _vec(gate, y), res, 1 / s, n8, y.shape[-1] // 8)
    return res


def rms_rope128_half(  # noqa: PLR0913 - one stream's projection, weights, frequencies and position
    y: torch.Tensor, weight: torch.Tensor, frequencies: torch.Tensor, out: torch.Tensor, s: float, *, offset: int
) -> torch.Tensor:
    """`lora_rms_rope128` of `y / s` (fp16 `[1, T, H * 128]`) without a LoRA term, to fp16 `out`."""
    tokens, heads = y.shape[1], out.shape[2]
    if (
        y.shape != (1, tokens, heads * 128)
        or out.shape != (1, frequencies.shape[0], heads, 128)
        or not y.dtype == out.dtype == torch.float16
        or weight.shape != (128,)
        or weight.dtype != torch.float32
        or frequencies.shape[1:] != (1, 64)
        or frequencies.dtype != torch.complex64
        or not 0 <= offset <= out.shape[1] - tokens
        or any(t.device != y.device or not t.is_contiguous() for t in (y, weight, frequencies, out))
    ):
        msg = "Expected contiguous fp16 projections, FP32 weights and complex64 frequencies on one CUDA device"
        raise ValueError(msg)
    rows = tokens * heads
    if rows:
        _run(
            "nf4_rms_rope128_half",
            rows * 32,
            y,
            weight,
            torch.view_as_real(frequencies),
            out,
            1 / s,
            rows,
            heads,
            offset,
        )
    return out


def _run(name: str, n8: int, x: torch.Tensor, *args: torch.Tensor | float | None) -> None:
    load(x.device).launch(name, *kernels.linear(n8), x, *args)


def lora_f32(y: torch.Tensor, lora: torch.Tensor) -> torch.Tensor:
    """`y.float() + lora` (both bf16, same shape) as a new fp32 tensor."""
    n8 = _n8(y, lora)
    out = torch.empty_like(y, dtype=torch.float32)
    _run("nf4_lora_f32", n8, y, lora, out, n8)
    return out


def lora_bf16(y: torch.Tensor, lora: torch.Tensor) -> torch.Tensor:
    """`(y.float() + lora).to(bfloat16)` (= `y + lora` in bf16)."""
    n8 = _n8(y, lora)
    out = torch.empty_like(y)
    _run("nf4_lora_bf16", n8, y, lora, out, n8)
    return out


def lora_gelu_bf16(y: torch.Tensor, lora: torch.Tensor) -> torch.Tensor:
    """`F.gelu(y.float() + lora, approximate="tanh").to(bfloat16)`."""
    n8 = _n8(y, lora)
    out = torch.empty_like(y)
    _run("nf4_lora_gelu_bf16", n8, y, lora, out, n8)
    return out


def lora_gate_res(y: torch.Tensor, lora: torch.Tensor, gate: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    """`res += (y.float() + lora) * gate` in place (`res` fp32, `gate` bf16 over the last dim)."""
    n8 = _n8(y, lora, res)
    _run("nf4_lora_gate_res", n8, y, lora, _vec(gate, y), res, n8, y.shape[-1] // 8)
    return res


def mod_bf16(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """`(x * scale + shift).to(bfloat16)` (`x` fp32, `scale` / `shift` bf16 over the last dim)."""
    n8 = _n8(x)
    out = torch.empty_like(x, dtype=torch.bfloat16)
    _run("nf4_mod_bf16", n8, x, _vec(scale, x), _vec(shift, x), out, n8, x.shape[-1] // 8)
    return out


def rms_rope_bf16(x: torch.Tensor, w: torch.Tensor, f: torch.Tensor, out: torch.Tensor, t0: int) -> torch.Tensor:
    """`out[:, t0 : t0 + T] = rope(x * rsqrt(x.pow(2).mean(-1) + 1e-6) * w, f).to(bfloat16)`: RMS norm + RoPE of q / k.

    `x` fp32 `[1, T, H, D]`, `w` fp32 `[D]`, `f` complex64 `[T_all, 1, D / 2]` (the joint sequence), `out` bf16
    `[1, T_all, H, D]`; all contiguous. The mean stays PyTorch's (its reduction order), the rest is one kernel.
    """
    if not all(t.is_contiguous() for t in (x, w, f, out)) or x.shape[0] != 1 or out.shape[2:] != x.shape[2:]:
        msg = "rms_rope_bf16 needs contiguous tensors, batch 1, matching heads"
        raise ValueError(msg)
    n2, half = x.numel() // 2, x.shape[-1] // 2
    v = x.pow(2).mean(-1)
    _run("nf4_rms_rope_bf16", n2, x, v, w, torch.view_as_real(f), out, n2, x.shape[2], half, t0)
    return out


def lora_rms_rope128(  # noqa: PLR0913 - one stream's projections, weights, frequencies and position
    base: torch.Tensor,
    lora: torch.Tensor | None,
    weight: torch.Tensor,
    frequencies: torch.Tensor,
    out: torch.Tensor,
    *,
    offset: int,
) -> torch.Tensor:
    """Write one stream's BF16 Q/K projections to its range of the joint, rotary-embedded sequence.

    `base` and optional `lora` are `[1, T, H * 128]`. Their sum, RMS norm and rotary embedding are computed in FP32
    and rounded once to BF16 in `out` (`[1, T_all, H, 128]`). The frequency table is complex64 `[T_all, 1, 64]`.
    """
    if out.ndim != 4 or base.ndim != 3:  # noqa: PLR2004 - the stated tensor layouts
        msg = "Expected Q/K projections [1, T, H * 128] and output [1, T_all, H, 128]"
        raise ValueError(msg)
    tokens, heads = base.shape[1], out.shape[2]
    tensors = (base, weight, frequencies, out) if lora is None else (base, lora, weight, frequencies, out)
    if (
        out.shape[0] != 1
        or out.shape[3] != 128  # noqa: PLR2004 - one 128-wide head
        or base.shape != (1, tokens, heads * 128)
        or base.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or weight.shape != (128,)
        or weight.dtype != torch.float32
        or frequencies.shape != (out.shape[1], 1, 64)
        or frequencies.dtype != torch.complex64
        or not 0 <= offset <= out.shape[1] - tokens
        or (lora is not None and (lora.shape != base.shape or lora.dtype != base.dtype))
        or not base.is_cuda
        or any(t.device != base.device or not t.is_contiguous() or t.data_ptr() % 8 for t in tensors)
    ):
        msg = "Expected contiguous BF16 projections, FP32 weights and complex64 frequencies on one CUDA device"
        raise ValueError(msg)
    rows = tokens * heads
    if rows:
        rot = torch.view_as_real(frequencies)
        _run("nf4_lora_rms_rope128", rows * 32, base, lora, weight, rot, out, rows, heads, offset)
    return out
