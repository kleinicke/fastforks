"""Grounding DINO in fp16: multi-scale bilinear sampling with the attention-weighted reduction."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {
    "deform_sample": "ppppppiiiiiil",
    "deform_sample8": "ppppppiiiiiil",
    "deform_sample8_offsets": "pppppppiiiiiil",
    "fusion_col_stats": "pppiii",  # not called any more (`gdino`), as `fusion_probs`: goes with the next build
    "fusion_probs": "pppppiiii",
}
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
