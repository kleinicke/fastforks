"""A Swin block's MLP half (LayerNorm, fc1, GELU, fc2, residual) in one in-place kernel (`swin_mlp.cu`).

`prepare` pads and lays out the weights once (`Prepared`); `mlp_` runs `x += fc2(gelu(fc1(norm(x))))` (pre-norm) or
`x += norm(fc2(gelu(fc1(x))))` (post-norm) on contiguous fp16 rows. Widths with a kernel: `WIDTHS` (C, padded K).
With `add` (and `add2`, `gate`) the residual is `x + add + scale2 * add2 * gate` (the attention half's projection,
HAT's convolution and its channel attention), summed by the kernel and written into `add`.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch

from fastforks._core.kernels import cubin_library, shared_memory

# C -> padded fc1 K / fc2 rows
WIDTHS = {144: 144, 180: 192, 212: 224, 240: 240, 244: 256, 276: 288, 308: 320}
_HC = 16  # hidden chunk (columns of fc1 per step)
# kernel -> warps per block (16 rows each)
CONFIGS = {
    "swin_mlp_pre_144": 16, "swin_mlp_pre_192": 8, "swin_mlp_pre_224": 8, "swin_mlp_pre_240": 7,
    "swin_mlp_pre_256": 6, "swin_mlp_pre_288": 5, "swin_mlp_pre_320": 4, "swin_mlp_post_192": 8,
}  # fmt: skip
if torch.version.hip:  # `swin_mlp.hip.cu`
    CONFIGS = {name: 1 for name in CONFIGS if not name.endswith(("288", "320"))}
_NAMES = list(CONFIGS)
# p: pointer, l: int64, i: int32, f: float (the extern "C" kernels in swin_mlp.cu)
SIGNATURES = dict.fromkeys(_NAMES, "ppliippppppfppifpl")
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


class Prepared(NamedTuple):
    """Padded weights of one MLP (+ its LayerNorm) and the kernel that runs them."""

    kernel: str
    rows: int  # rows per block
    smem: int
    hidden: int  # padded hidden width (multiple of the chunk)
    w1: torch.Tensor  # [HP, CP] fp16
    b1: torch.Tensor  # [HP] fp32
    w2: torch.Tensor  # [HP / HC, CP, HC] fp16 (chunk-major)
    b2: torch.Tensor  # [C] fp32
    gamma: torch.Tensor  # [C] fp32
    beta: torch.Tensor  # [C] fp32
    eps: float


def _smem(warps: int, cp: int) -> int:
    if torch.version.hip:
        return 0  # the kernels declare their own
    return 2 * (16 * warps * (cp + 8) + 2 * _HC * (cp + 8) + 2 * cp * (_HC + 8))


def supported(channels: int, device: torch.device, *, post: bool = False) -> bool:
    """Whether a kernel covers C = `channels` (any hidden width, padded to the chunk) and fits `device` (not Turing)."""
    cp = WIDTHS.get(channels, 0)
    warps = CONFIGS.get(f"swin_mlp_{'post' if post else 'pre'}_{cp}")
    return warps is not None and _smem(warps, cp) <= shared_memory(device)


def prepare(fc1: torch.nn.Linear, fc2: torch.nn.Linear, norm: torch.nn.LayerNorm, *, post: bool = False) -> Prepared:
    """Pad the weights of `fc2(gelu(fc1(.)))` and `norm` for the kernel (same device, fp16 weights)."""
    c, h = fc1.in_features, fc1.out_features
    cp = WIDTHS[c]
    kernel = f"swin_mlp_{'post' if post else 'pre'}_{cp}"
    warps, hc = CONFIGS[kernel], _HC
    hp = -(-h // hc) * hc
    dev = fc1.weight.device
    w1 = torch.zeros(hp, cp, dtype=torch.float16, device=dev)
    w1[:h, :c] = fc1.weight.detach()
    b1 = torch.zeros(hp, dtype=torch.float32, device=dev)
    if fc1.bias is not None:
        b1[:h] = fc1.bias.detach().float()
    w2 = torch.zeros(cp, hp, dtype=torch.float16, device=dev)
    w2[:c, :h] = fc2.weight.detach()
    w2 = w2.view(cp, hp // hc, hc).transpose(0, 1).contiguous()
    b2 = fc2.bias.detach().float().contiguous() if fc2.bias is not None else torch.zeros(c, device=dev)
    return Prepared(
        kernel, 16 * warps, _smem(warps, cp), hp, w1, b1, w2, b2,
        norm.weight.detach().float().contiguous(), norm.bias.detach().float().contiguous(), float(norm.eps),
    )  # fmt: skip


def mlp_(  # noqa: PLR0913 - the rows, the weights and the optional residual terms
    x: torch.Tensor,
    p: Prepared,
    *,
    add: torch.Tensor | None = None,
    add2: torch.Tensor | None = None,
    scale2: float = 1.0,
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """`x += mlp` in place on contiguous fp16 CUDA rows [..., C] (8-byte aligned); returns `x`.

    `add` (like `x`, not overlapping it) and `add2` (only with `add`; `x`'s shape, rows evenly strided by a multiple of
    4 halves, dense, 8-byte aligned: `row_stride`): the residual is `x + add + scale2 * add2` in the unfused adds'
    rounding; `r + mlp(r)` goes into `add` (returned), `x` is only read. `gate` (only with `add2`; contiguous fp16
    `[B, C]`, `x` `[B, ..., C]`): `add2` times its batch's row of `gate` first (rounded, as `add2 * gate`).
    """
    if (add2 is not None and add is None) or (gate is not None and add2 is None):
        msg = "`add2` needs `add`, `gate` needs `add2`"
        raise ValueError(msg)
    out = x if add is None else add
    c = x.shape[-1]
    m = x.numel() // c if c else 0
    if m:
        lda = row_stride(add2) if add2 is not None else 0
        hw = m // gate.shape[0] if gate is not None else 0
        load(x.device).launch(
            p.kernel, (-(-m // p.rows), 1, 1), (2 * p.rows, 1, 1),
            x, out, m, c, p.hidden, p.w1, p.b1, p.w2, p.b2, p.gamma, p.beta, p.eps, add, add2, lda, scale2, gate, hw,
            smem=p.smem,
        )  # fmt: skip
    return out


def row_stride(t: torch.Tensor) -> int | None:
    """The stride between the rows of `t` [..., C] if they are evenly strided with dense rows, else None."""
    if t.dim() < 2 or t.stride(-1) != 1:  # noqa: PLR2004 - rows
        return None
    expected = t.stride(-2)
    for size, stride in zip(reversed(t.shape[:-1]), reversed(t.stride()[:-1]), strict=True):
        if size != 1 and stride != expected:
            return None
        expected *= size
    return t.stride(-2)
