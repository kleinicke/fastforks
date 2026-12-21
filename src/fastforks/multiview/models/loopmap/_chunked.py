"""Bounded global attention for a single LoopMap scene under CUDA BF16 autocast."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from .net.memory_efficient_inference import frame_chunks, run_frame_block_chunked, run_register_block

if TYPE_CHECKING:
    from .net import LoopMap
    from .net.layers.attention import SelfAttention


def _global_block(block: torch.nn.Module, tokens: torch.Tensor, capacity: int) -> None:
    """Keep global K/V and one chunk of queries. Update each residual only after reading its query."""
    attention = cast("SelfAttention", block.attn)
    norm1 = cast("torch.nn.Module", block.norm1)
    norm2 = cast("torch.nn.Module", block.norm2)
    ls1 = cast("torch.nn.Module", block.ls1)
    ls2 = cast("torch.nn.Module", block.ls2)
    mlp = cast("torch.nn.Module", block.mlp)
    q_norm = cast("torch.nn.LayerNorm", attention.q_norm)
    k_norm = cast("torch.nn.LayerNorm", attention.k_norm)
    _, count, width = tokens.shape
    heads = attention.num_heads

    def project(start: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = tokens[:, start : start + capacity]
        packed = attention.qkv(norm1(x)).view(1, x.shape[1], 3, heads, width // heads)
        q, k, v = packed.unbind(2)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    keys = tokens.new_empty((1, heads, count, width // heads), dtype=torch.bfloat16)
    values = torch.empty_like(keys)

    def store(start: int) -> torch.Tensor:
        q, k, v = project(start)
        keys[:, :, start : start + capacity].copy_(k_norm(k))
        values[:, :, start : start + capacity].copy_(v)
        return q

    def apply(start: int, query: torch.Tensor) -> None:
        x = tokens[:, start : start + capacity]
        attended = F.scaled_dot_product_attention(query, keys, values)
        del query
        update = attention.proj_drop(attention.proj(attended.transpose(1, 2).reshape_as(x)))
        state = x + ls1(update)
        x.copy_(state + ls2(mlp(norm2(state))))

    # End with the first full chunk so its queries go straight to SDPA, even for a tiny tail.
    rest = range(capacity, count, capacity)
    for start in rest:
        store(start)
    apply(0, q_norm(store(0)).bfloat16())
    for start in rest:
        apply(start, q_norm(project(start)[0]).bfloat16())


def refine(
    net: LoopMap,
    images: torch.Tensor,
    original: torch.Tensor,
    latent: torch.Tensor | None,
    *,
    dense: bool,
) -> tuple[list[torch.Tensor | None], int, torch.Tensor]:
    """Run the same whole-frame tiles and global query ranges as memory-efficient inference."""
    config = net.memory_efficient_inference
    assert config is not None  # noqa: S101 - dispatch requires chunking
    agg = net.aggregator
    _, frames, length, width = original.shape
    frame_limit = config.frames_per_chunk(length)
    grid = (images.shape[-2] // net.patch_size, images.shape[-1] // net.patch_size)
    # The in-place updates must never overwrite replay inputs or the previous stopping state.
    if latent is None:
        tokens = original.to(images.device, copy=True, memory_format=torch.contiguous_format)
    else:
        tokens = torch.empty(original.shape, device=images.device, dtype=torch.float32)
        with torch.autocast("cuda", enabled=False):
            for part in frame_chunks(frames, frame_limit):
                tokens[:, part] = net._fuse_tokens(  # noqa: SLF001 - released projection
                    original[:, part].to(images.device), latent[:, part].to(images.device)
                )
    outputs: list[torch.Tensor | None] = [None] * agg.depth
    with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
        rope = agg.patch_rope(grid, images.device)
        for i, (frame, inter) in enumerate(zip(agg.frame_blocks, agg.inter_frame_blocks, strict=True)):
            run_frame_block_chunked(frame, tokens.flatten(0, 1), rope, frame_limit)
            pair = None
            if dense and i in agg.cached_layer_indices:
                pair = original.new_empty((1, frames, length, width * 2))
                pair[..., :width].copy_(tokens)
            if agg.inter_frame_attention_types[i] == "global":
                _global_block(inter, tokens.flatten(1, 2), config.chunk_tokens)
            else:
                run_register_block(inter, tokens, agg.patch_token_start)
            if pair is not None:
                pair[..., width:].copy_(tokens)
                outputs[i] = pair
    return outputs, net.patch_token_start, tokens.to(original.device)
