"""SAM 2's per-variant parameters and fixed sizes (no torch: shared by the torch and the MLX runners)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["LOGIT_CLAMP", "PATCH_STRIDE", "PROMPT_DIM", "STABILITY", "STRIDE", "Params"]

PROMPT_DIM = 256  # fixed: SAM 2's FPN / prompt / mask-decoder width (all released checkpoints)
PATCH_STRIDE = 4  # fixed: Hiera's patch-embedding stride (all released checkpoints)
STRIDE = 16  # fixed: SAM 2's image-embedding stride (all released checkpoints)
STABILITY = (0.05, 0.98)  # fixed: upstream build_sam2 post-processing (stability delta, threshold)
LOGIT_CLAMP = 32.0  # fixed: upstream SAM2ImagePredictor clamps the returned low-resolution logits


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params`."""

    image_size: int  # square encoder input side
    embed_dim: int  # Hiera stage-1 width (doubles per stage)
    num_heads: int  # Hiera stage-1 heads (double per stage)
    stages: list[int]  # blocks per Hiera stage
    global_att_blocks: list[int]  # blocks with global attention
    window_spec: list[int]  # attention window per stage
    pos_embed_size: list[int]  # background position-embedding grid (upstream window_pos_embed_bkg_spatial_size)
    kf_score_weight: float  # SAMURAI motion weight
    samurai: bool  # option: `video` as SAMURAI
    cuda_graphs: bool  # replay the prompt decoder on CUDA
    cuda_graphs_encoder: bool  # also replay the image encoder when CUDA graphs are enabled
