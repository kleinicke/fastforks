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
    lib = load(value.device)
    vec = (
        channels % _VEC == 0
        and levels <= _VEC_LEVELS
        and "deform_sample8" in lib.symbols
        and value.data_ptr() % 16 == 0
        and max(out.numel(), loc.numel()) < _VEC_INDEX
    )
    lib.launch(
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

    q / image_values `[B, image tokens, heads * d]`, k / text_values `[B, text tokens, heads * d]` (q or k already
    scaled), masks True = padding. Returns the image `[B, image tokens, heads * d]` and text `[B, text tokens, heads *
    d]` outputs. A build with only the sampler uses two SDPA calls. With both softmax kernels the logits are one GEMM
    `[B, heads, image, text]` (text padded to a multiple of 8); image queries
    softmax its rows over the text tokens, text queries its columns over the image tokens (both in float).
    """
    b, nv, width = q.shape
    nt = k.shape[1]
    d = width // heads
    ntp = -(-nt // 8) * 8
    if q.dtype != torch.float16 or not q.is_cuda or ntp > _FUSION_TEXT or width != heads * d or d % 8:
        msg = "The fused fusion softmax needs CUDA fp16, at most 256 text tokens and a head size divisible by 8"
        raise ValueError(msg)
    lib = load(q.device)
    from fastforks._optimize.conv_ops import lin  # noqa: PLC0415 - it imports the kernels package

    def split(t: torch.Tensor) -> torch.Tensor:
        return t.view(b, t.shape[1], heads, d).transpose(1, 2)

    # The published desktop sampler predates the two softmax kernels. Use the same two attentions as
    # Grounding DINO's small-input path on that build, without materialising a dense logits matrix.
    if not {"fusion_col_stats", "fusion_probs"} <= lib.symbols:
        mt = None if text_pad is None else ~text_pad.bool()[:, None, None, :]
        mv = None if image_pad is None else ~image_pad.bool()[:, None, None, :]
        qv, kt = split(q), split(k)
        ov = F.scaled_dot_product_attention(qv, kt, split(text_values), attn_mask=mt, scale=1.0)
        ot = F.scaled_dot_product_attention(kt, qv, split(image_values), attn_mask=mv, scale=1.0)
        return ov.transpose(1, 2).reshape(b, nv, width), ot.transpose(1, 2).reshape(b, nt, width)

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

    s = q.new_empty((heads, nv, ntp))  # one GEMM per head
    for out, x, w in zip(s, q[0].split(d, 1), split(k)[0].contiguous(), strict=True):
        lin(x, w, out=out)
    chunks = -(-nv // _FUSION_CHUNK)
    part = s.new_empty((b * heads, chunks, ntp, 2), dtype=torch.float32)
    lib.launch("fusion_col_stats", (chunks, b * heads, 1), (128, 1, 1), s, vmask, part, nv, ntp, heads)
    top = part[..., 0].amax(1, keepdim=True)
    lse = (top + (part[..., 1] * (part[..., 0] - top).exp()).sum(1, keepdim=True).log()).squeeze(1).contiguous()
    pt = torch.empty_like(s)
    rows = b * heads * nv
    lib.launch("fusion_probs", ((rows + 7) // 8, 1, 1), (256, 1, 1), s, pt, lse, tmask, vmask, nv, ntp, heads, rows)
    image = q.new_empty((nv, width))
    for out, x, w in zip(image.split(d, 1), s, split(text_values)[0].mT.contiguous(), strict=True):
        lin(x, w, out=out)
    text = torch.matmul(pt.transpose(-1, -2), split(image_values)[0])[:, :nt]
    return image[None], text.transpose(0, 1).reshape(b, nt, width)
