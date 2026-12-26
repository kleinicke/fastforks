"""Grounding DINO in fp16: multi-scale bilinear sampling with the attention-weighted reduction; the fusion softmax."""

from pathlib import Path

import torch
import torch.nn.functional as F

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {
    "deform_sample": "ppppppiiiiiil",
    "deform_sample8": "ppppppiiiiiil",
    "deform_sample8_offsets": "pppppppiiiiiil",
    "fusion_col_stats": "pppiii",
    "fusion_probs": "pppppiiii",
}
_FUSION_TEXT = 256  # most (padded) text tokens of `fusion`
_FUSION_CHUNK = 256  # image tokens per fusion_col_stats block
_VEC = 8  # channels per lane of deform_sample8
_VEC_LEVELS = 8
_VEC_INDEX = 1 << 30
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def sample(value, shapes, shapes_list, start, loc, weights, step, reference=None):  # noqa: ANN001, ANN201, ARG001, PLR0913, PLR0917 - transformers attention callback
    """Sample packed value levels using the original zero-padded, align_corners=False grid.

    With `reference` `[B, Q, L, 2]`, `loc` are offsets from it in pixels: positions `reference + loc / (w, h)`.
    """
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
    if reference is not None and (reference.shape != (batch, queries, levels, 2) or reference.dtype != loc.dtype):
        msg = "The fused sampler requires fp16 reference points [batch, queries, levels, 2]"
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
    points_at = [loc]
    if reference is not None and vec and "deform_sample8_offsets" in lib.symbols:
        name, points_at = "deform_sample8_offsets", [loc, reference.contiguous()]
    else:
        name = "deform_sample8" if vec else "deform_sample"
        if reference is not None:
            points_at = [(reference[:, :, None, :, None] + loc / shapes.flip(1)[:, None]).contiguous()]
    lib.launch(
        name,
        *(linear(out.numel() // _VEC, 128) if vec else linear(out.numel())),
        value,
        shapes.contiguous(),
        start.contiguous(),
        *points_at,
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


def fusion(  # noqa: PLR0913, PLR0917 - the image tokens, the text side's factors and the two masks
    x: torch.Tensor,
    keys: torch.Tensor,
    key_bias: torch.Tensor,
    values: torch.Tensor,
    value_bias: torch.Tensor,
    text_pad: torch.Tensor | None,
    image_pad: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grounding DINO's image <-> text attention from one logits matrix (upstream's float16 logits).

    x `[B, image tokens, D]`; per head and text token the logits' weights `keys` `[B, heads, text tokens, D]` with
    `key_bias` `[B, heads, text tokens]` and the output `values` `[B, heads, text tokens, D]`; masks True = padding.
    The logits `x @ keys^T + key_bias` are one GEMM per head (text padded to a multiple of 8). Image queries softmax
    their rows over the text tokens, text queries their columns over the image tokens (both in float).

    Returns `x` plus the image tokens' values summed over the heads and `value_bias`, `[B, image tokens, D]`, and per
    head and text token the attended mean of `x`, `[B, heads, text tokens, D]`.
    """
    b, nv, width = x.shape
    heads, nt = keys.shape[1:3]
    ntp = -(-nt // 8) * 8
    if x.dtype != torch.float16 or not x.is_cuda or ntp > _FUSION_TEXT or width % 8:
        msg = "The fused fusion softmax needs CUDA fp16, at most 256 text tokens and a width divisible by 8"
        raise ValueError(msg)
    lib = load(x.device)
    from fastforks._optimize.conv_ops import lin  # noqa: PLC0415 - it imports the kernels package

    if b > 1:  # the kernels take one image
        parts = [
            fusion(
                x[i : i + 1],
                keys[i : i + 1],
                key_bias[i : i + 1],
                values[i : i + 1],
                value_bias,
                None if text_pad is None else text_pad[i : i + 1],
                None if image_pad is None else image_pad[i : i + 1],
            )
            for i in range(b)
        ]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    x = x[0]
    keys, values = (F.pad(t[0], (0, 0, 0, ntp - nt)) for t in (keys, values))
    key_bias = F.pad(key_bias[0], (0, ntp - nt))
    tmask = x.new_zeros((b, nt), dtype=torch.bool) if text_pad is None else text_pad.to(torch.bool)
    tmask = F.pad(tmask, (0, ntp - nt), value=True).contiguous()
    vmask = x.new_zeros((b, nv), dtype=torch.bool) if image_pad is None else image_pad.to(torch.bool).contiguous()

    s = x.new_empty((heads, nv, ntp))
    for out, w, c in zip(s, keys, key_bias, strict=True):
        lin(x, w, c, out=out)
    chunks = -(-nv // _FUSION_CHUNK)
    part = s.new_empty((heads, chunks, ntp, 2), dtype=torch.float32)
    lib.launch("fusion_col_stats", (chunks, heads, 1), (128, 1, 1), s, vmask, part, nv, ntp, heads)
    top = part[..., 0].amax(1, keepdim=True)
    lse = (top + (part[..., 1] * (part[..., 0] - top).exp()).sum(1, keepdim=True).log()).squeeze(1).contiguous()
    pt = torch.empty_like(s)
    rows = heads * nv
    lib.launch("fusion_probs", ((rows + 7) // 8, 1, 1), (256, 1, 1), s, pt, lse, tmask, vmask, nv, ntp, heads, rows)
    text = torch.stack([torch.mm(p.mT, x) for p in pt])[:, :nt]  # cuBLAS: a sum over every image token in float32
    del pt
    values = values.mT.contiguous()
    image = lin(s[0], values[0], value_bias, res=x)
    for p, w in zip(s[1:], values[1:], strict=True):
        image = lin(p, w, res=image)
    return image[None], text[None]
