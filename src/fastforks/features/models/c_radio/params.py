"""C-RADIO variant `params` (torch-free: the MLX runner reads it without importing PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` / variant `params` / `[options]`."""

    library: str  # "timm": the network is timm's VisionTransformer
    embed_dim: int
    depth: int
    num_heads: int
    mlp_ratio: float  # MLP width / embed_dim (SO400M: 4304 / 1152)
    summary_tokens: int  # prefix rows that are summary tokens, one per teacher (v3: 4, v4: 3); the rest are registers
    layer_scale: bool  # B / L: LayerScale in the blocks
    pos_align_corners: bool  # the position-table resampling's `align_corners` (B / H: true, L / g: false; upstream)
    fp16_accumulate: bool  # portable: cuBLAS fp16 accumulation in the GEMMs (option)
    fp32_accumulate: bool  # kernels: every GEMM through cuBLAS with fp32 accumulation (option)
    stream: bool = False
