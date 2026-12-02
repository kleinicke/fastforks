"""GMFlow's card parameters and fixed scale schedule (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass

SCALES = {  # card `scales` -> per scale (attn_splits, corr_radius, prop_radius), upstream scripts/gmflow_evaluate.sh
    1: ((2, -1, -1),),
    2: ((2, -1, -1), (8, 4, 1)),
}
REFINE_RADIUS = 4  # fixed: upstream's correlation radius of the refinement (the block's weights are made for 81 values)


@dataclass(frozen=True)
class Params:
    """Card `[params]` + load options."""

    scales: int  # 1: matching at 1/8; 2: at 1/8, then 1/4 (upstream num_scales; upsample_factor 8 / 4)
    refine: int  # local regression refinements after the last scale (upstream num_reg_refine; 0 = no refinement block)
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes
