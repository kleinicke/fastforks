"""ViTPose's network sizes, constants and options: the torch-free part (`net.py` and `mlx.py` import them)."""

from __future__ import annotations

from dataclasses import dataclass

PATCH = 16  # fixed: architecture (patch size)
PATCH_PAD = 2  # fixed: architecture (the reference's patch conv padding)
EPS = 1e-12  # fixed: architecture (LayerNorm eps of the reference config)
UPSAMPLE = 4  # fixed: architecture (simple decoder scale factor)
SIGMA = 0.8  # fixed: reference DARK blur sigma
RADIUS = 5  # fixed: reference DARK blur radius (kernel 11)
PADDING = 1.25  # fixed: reference crop padding (box_to_center_and_scale)
CLIP = (0.001, 50.0)  # fixed: reference DARK clip before the log


@dataclass(frozen=True)
class Arch:
    """Card `[params]` + variant `params`."""

    dim: int  # hidden size
    depth: int  # blocks
    heads: int  # attention heads
    part: int  # ViTPose++: expert channels of the MoE MLP (0: plain MLP)
    experts: int  # ViTPose++: experts (training datasets); 0 for plain ViTPose
    decoder: str  # "classic" | "simple"
    keypoints: int  # heatmap channels
    height: int  # network input height
    width: int  # network input width


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    fp32_accumulate: bool  # kernels: every GEMM through cuBLAS with fp32 accumulation (option)
    stream: bool = False
