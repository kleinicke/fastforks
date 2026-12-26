"""frame_attn: a temporal (across-frames) transformer's pieces on frame-major fp16 token rows.

Rows are `[B, F, P, C]` flattened (batch, frame, position, channel): the NHWC feature maps of F frames, so a motion
module runs on them with no layout copies. `attention` mixes the F <= 32 frames of each position (fp32 scores,
softmax and sum); `layer_norm` (+ a per-frame positional encoding), `geglu` and `group_norm` are the glue around the
GEMMs, in fp32 arithmetic with fp16 storage. GroupNorm sums in a fixed order (no atomics): runs are bit-identical.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

HEAD_DIMS = (8, 16, 24, 32, 40, 48, 64)
MAX_FRAMES = 32
_ATTN = "ppppiiiiiif"  # q k v o, F P H, ldq ldk ldo, scale * log2(e)
SIGNATURES = {
    **{f"fa_attn_hd{d}": _ATTN for d in HEAD_DIMS},
    "fa_ln": "pipipppiiiifi",
    "fa_geglu": "ppli",
    "fa_gn_part": "piiiipp",
    "fa_gn_final": "piiiffpppppi",
    "fa_gn_apply": "ppppiil",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def _rows(t: torch.Tensor, c: int) -> bool:
    """fp16 CUDA rows of `c` channels with a 16-byte aligned row stride and unit channel stride."""
    return (
        t.dtype == torch.float16
        and t.is_cuda
        and t.shape[-1] == c
        and t.stride(-1) == 1
        and t.stride(-2) % 8 == 0
        and t.data_ptr() % 16 == 0
    )


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """`t` contiguous fp16 at a 16-byte aligned address (a copy if not: the small norm parameters)."""
    t = t.to(torch.float16).contiguous()
    return t if t.data_ptr() % 16 == 0 else t.clone()


def attention_supported(qkv: torch.Tensor, frames: int, heads: int) -> bool:
    """Whether `attention` takes this packed `[B * F * P, 3 C]` projection."""
    c = qkv.shape[-1] // 3
    return (
        qkv.dim() == 2  # noqa: PLR2004
        and qkv.is_contiguous()
        and _rows(qkv, 3 * c)
        and c % heads == 0
        and c // heads in HEAD_DIMS
        and 0 < frames <= MAX_FRAMES
        and qkv.shape[0] % frames == 0
    )


def attention(qkv: torch.Tensor, frames: int, positions: int, heads: int, scale: float) -> torch.Tensor:
    """Per position, `softmax(scale q k^T) v` over the frames for the packed rows `qkv` `[B * F * P, 3 C]` = `[q|k|v]`.

    Returns `[B * F * P, C]` fp16 in the same row order (the heads concatenated, as before the output projection).
    """
    if not attention_supported(qkv, frames, heads) or qkv.shape[0] % (frames * positions):
        msg = "frame_attn: qkv must be contiguous fp16 CUDA [B * F * P, 3 C] with F <= 32 and a supported head dim"
        raise ValueError(msg)
    c = qkv.shape[1] // 3
    d, b = c // heads, qkv.shape[0] // (frames * positions)
    o = qkv.new_empty((qkv.shape[0], c))
    hb = min(heads, 8)
    load(qkv.device).launch(
        f"fa_attn_hd{d}", (positions, b, -(-heads // 8)), (32 * hb, 1, 1),
        qkv, qkv[:, c:], qkv[:, 2 * c:], o, frames, positions, heads, 3 * c, 3 * c, c, scale * math.log2(math.e),
        smem=2 * frames * hb * d * 2,
    )  # fmt: skip
    return o


def layer_norm(  # noqa: PLR0913 - the norm and its optional encoding
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    *,
    pe: torch.Tensor | None = None,
    positions: int = 1,
) -> torch.Tensor:
    """LayerNorm of the contiguous fp16 rows `x` `[M, C]` (C % 64 == 0, <= 1024), plus `pe[(row // positions) % F]`.

    `pe` (fp16 `[F, C]`) is added to the fp16-rounded norm (as `norm(x) + pe` in fp16).
    """
    m, c = x.shape
    if c % 64 or c > 1024 or not x.is_contiguous() or not _rows(x, c):  # noqa: PLR2004
        msg = "frame_attn: layer_norm needs contiguous fp16 CUDA rows with C % 64 == 0, C <= 1024"
        raise ValueError(msg)
    weight, bias = _aligned(weight), _aligned(bias)
    pe = None if pe is None else _aligned(pe)
    y = torch.empty_like(x)
    f = 1 if pe is None else pe.shape[0]
    s = 8 if c <= 256 else 16 if c <= 512 else 32  # noqa: PLR2004 - lanes per row: <= 4 vectors per lane
    load(x.device).launch(
        "fa_ln", (-(-m * s // 256), 1, 1), (256, 1, 1), x, c, y, c, weight, bias, pe, positions, f, m, c, eps, s
    )  # fmt: skip
    return y


def geglu(u: torch.Tensor) -> torch.Tensor:
    """`a * gelu(g)` (exact GELU, rounded to fp16 first) of the contiguous GEGLU projection `u` `[M, 2 N] = [a | g]`."""
    m, n2 = u.shape
    n = n2 // 2
    if n % 8 or not u.is_contiguous() or not _rows(u, n2) or m * n // 8 >= 2**31:
        msg = "frame_attn: geglu needs contiguous fp16 CUDA [M, 2 N] with N % 8 == 0, M N / 8 < 2^31"
        raise ValueError(msg)
    out = u.new_empty((m, n))
    total = m * n // 8
    load(u.device).launch("fa_geglu", (-(-total // 256), 1, 1), (256, 1, 1), u, out, total, n)
    return out


def group_norm_affine(
    x: torch.Tensor, groups: int, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The float32 `[N, C]` scale and shift that `group_norm` applies to each image's channels."""
    n, c = x.shape[0], x.shape[-1]
    p = x.numel() // (n * c)
    if c % 8 or c % groups or c > 2048 or not x.is_contiguous() or not _rows(x, c):  # noqa: PLR2004
        msg = "frame_attn: group_norm needs contiguous fp16 CUDA NHWC with C % 8 == 0, C <= 2048"
        raise ValueError(msg)
    k = load(x.device)
    vr = c // 8
    threads = vr * max(1, 256 // vr)
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    s = max(1, min(-(-2 * sms // n), -(-p // (threads // vr))))
    f32 = x.new_empty((n * s * groups + n * groups + 2 * n * c,), dtype=torch.float32)
    part, mean = f32[: n * s * groups], f32[n * s * groups : n * s * groups + n * groups]
    a, b = f32[n * s * groups + n * groups :].view(2, n, c).unbind(0)
    smem = (threads // vr) * c * 4
    cnt = float(p * (c // groups))
    for stage in (0, 1):
        k.launch("fa_gn_part", (s, n, 1), (threads, 1, 1), x, p, c, groups, s, mean if stage else None, part, smem=smem)
        k.launch(
            "fa_gn_final", (n, 1, 1), (max(32, -(-groups // 32) * 32), 1, 1),
            part, s, groups, c, cnt, eps, mean, weight, bias, a, b, stage,
        )  # fmt: skip
    return a, b


def group_norm(x: torch.Tensor, groups: int, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """GroupNorm of the contiguous NHWC fp16 `x` `[N, ..., C]` (each of the N images normalised over its positions)."""
    a, b = group_norm_affine(x, groups, weight, bias, eps)
    c = x.shape[-1]
    p, k = x.numel() // (x.shape[0] * c), load(x.device)
    y = torch.empty_like(x)
    total = x.numel() // 8
    k.launch("fa_gn_apply", (-(-total // 256), 1, 1), (256, 1, 1), x, y, a, b, p, c, total)
    return y
