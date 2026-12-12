"""Grounding DINO in fp16: multi-scale bilinear sampling with the attention-weighted reduction; the fusion softmax."""

from pathlib import Path

import torch
import torch.nn.functional as F

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {
    "deform_sample": "ppppppiiiiiil",
    "deform_sample8": "ppppppiiiiiil",
    "fusion_col_stats": "pppiii",
    "fusion_probs": "pppppiiii",
}
_FUSION_TEXT = 256  # most (padded) text tokens of `fusion`
_FUSION_CHUNK = 256  # image tokens per fusion_col_stats block
_VEC = 8  # channels per lane of deform_sample8
_VEC_LEVELS = 8
_VEC_INDEX = 1 << 30
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def sample(value, shapes, shapes_list, start, loc, weights, step):  # noqa: ANN001, ANN201, ARG001, PLR0913, PLR0917 - transformers attention callback
    """Sample packed value levels using the original zero-padded, align_corners=False grid."""
    batch, length, heads, channels = value.shape
    loc_batch, queries, loc_heads, levels, points, coords = loc.shape
    if value.dtype != torch.float16 or loc.dtype != value.dtype or weights.dtype != value.dtype:
        msg = "The fused sampler requires fp16 values, locations and weights"
        raise ValueError(msg)
    if (loc_batch, loc_heads, coords) != (batch, heads, 2) or weights.shape != loc.shape[:-1]:
        msg = "The fused sampler requires matching batch, head, query, level and point dimensions"
        raise ValueError(msg)
    if (
        shapes.dtype != torch.int64
        or start.dtype != torch.int64
        or shapes.shape != (levels, 2)
        or start.shape != (levels,)
    ):
        msg = "The fused sampler requires int64 spatial shapes [levels, 2] and level starts [levels]"
        raise ValueError(msg)
    if any(t.device != value.device for t in (shapes, start, loc, weights)):
        msg = "The fused sampler requires all tensors on the value device"
        raise ValueError(msg)
    out = value.new_empty((batch, queries, heads * channels))
    if not out.numel():
        return out
    value, loc = value.contiguous(), loc.contiguous()
    # Same operations per channel either way (bit-identical): 8 channels per lane where the layout allows
    vec = (
        channels % _VEC == 0
        and levels <= _VEC_LEVELS
        and value.data_ptr() % 16 == 0
        and max(out.numel(), loc.numel()) < _VEC_INDEX
    )
    load(value.device).launch(
        "deform_sample8" if vec else "deform_sample",
        *(linear(out.numel() // _VEC, 128) if vec else linear(out.numel())),
        value,
        shapes.contiguous(),
        start.contiguous(),
        loc,
        weights.contiguous(),
        out,
        length,
        queries,
        heads,
        channels,
        levels,
        points,
        out.numel(),
    )
    return out


def fusion(  # noqa: PLR0913, PLR0917 - the four projections and two masks of the fusion layer
    q: torch.Tensor,
    k: torch.Tensor,
    text_values: torch.Tensor,
    image_values: torch.Tensor,
    text_pad: torch.Tensor | None,
    image_pad: torch.Tensor | None,
    heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grounding DINO's image <-> text attention from one logits matrix (upstream's float16 logits).

    q / image_values `[B, image tokens, heads * d]` (q already scaled), k / text_values `[B, text tokens, heads * d]`,
    masks True = padding. Returns the image `[B, image tokens, heads * d]` and text `[B, text tokens, heads * d]`
    outputs. The logits are one GEMM `[B, heads, image, text]` (text padded to a multiple of 8); image queries
    softmax its rows over the text tokens, text queries its columns over the image tokens (both in float).
    """
    b, nv, width = q.shape
    nt = k.shape[1]
    d = width // heads
    ntp = -(-nt // 8) * 8
    if q.dtype != torch.float16 or not q.is_cuda or ntp > _FUSION_TEXT or width != heads * d or d % 8:
        msg = "The fused fusion softmax needs CUDA fp16, at most 256 text tokens and a head size divisible by 8"
        raise ValueError(msg)
    if b > 1:  # per image: heads and batch strides of one image fold into one batched GEMM, of several not
        parts = [
            fusion(
                q[i : i + 1],
                k[i : i + 1],
                text_values[i : i + 1],
                image_values[i : i + 1],
                None if text_pad is None else text_pad[i : i + 1],
                None if image_pad is None else image_pad[i : i + 1],
                heads,
            )
            for i in range(b)
        ]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    k, text_values = (F.pad(t, (0, 0, 0, ntp - nt)) for t in (k, text_values))
    tmask = q.new_zeros((b, nt), dtype=torch.bool) if text_pad is None else text_pad.to(torch.bool)
    tmask = F.pad(tmask, (0, ntp - nt), value=True).contiguous()
    vmask = q.new_zeros((b, nv), dtype=torch.bool) if image_pad is None else image_pad.to(torch.bool).contiguous()

    def split(t: torch.Tensor) -> torch.Tensor:
        return t.view(b, t.shape[1], heads, d).transpose(1, 2)

    s = torch.matmul(split(q), split(k).transpose(-1, -2))  # [B, heads, image, text]
    chunks = -(-nv // _FUSION_CHUNK)
    part = s.new_empty((b * heads, chunks, ntp, 2), dtype=torch.float32)
    lib = load(q.device)
    lib.launch("fusion_col_stats", (chunks, b * heads, 1), (128, 1, 1), s, vmask, part, nv, ntp, heads)
    top = part[..., 0].amax(1, keepdim=True)
    lse = (top + (part[..., 1] * (part[..., 0] - top).exp()).sum(1, keepdim=True).log()).squeeze(1).contiguous()
    pt = torch.empty_like(s)
    rows = b * heads * nv
    lib.launch("fusion_probs", ((rows + 7) // 8, 1, 1), (256, 1, 1), s, pt, lse, tmask, vmask, nv, ntp, heads, rows)
    image = q.new_empty((b, nv, heads, d))
    torch.matmul(s, split(text_values), out=image.transpose(1, 2))
    text = torch.matmul(pt.transpose(-1, -2), split(image_values))[:, :, :nt]
    return image.view(b, nv, width), text.transpose(1, 2).reshape(b, nt, width)
