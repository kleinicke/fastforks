"""SAM 3's options and constants (no torch: shared by the torch and the MLX runners)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BOX_BUCKET",
    "CONTEXT",
    "DETR_HEADS",
    "DIM",
    "GRID",
    "HEAD",
    "LOGIT_CLAMP",
    "MASK",
    "MAX_PTRS",
    "NUM_MASKMEM",
    "ROI",
    "SIZE",
    "UNUSED",
    "VISUAL",
    "WINDOW",
    "Params",
    "history_frames",
]

SIZE = 1008  # fixed: SAM 3 input side (upstream Sam3Processor resolution)
ROI = 7  # fixed: exemplar-box ROI-align output side (transformers `Sam3GeometryEncoderConfig.roi_size`)
WINDOW = 24  # fixed: ViT attention window (also the stored position-embedding grid, 336 / 14)
GRID = 72  # fixed: SAM 3 patch grid (1008 / 14); the processor always resizes to 1008 x 1008
HEAD = 64  # fixed: ViT head dim (1024 / 16 heads)
DIM = 256  # fixed: detector width
DETR_HEADS = 8  # fixed: heads of every 256-wide attention
CONTEXT = 32  # fixed: SAM 3's CLIP text context length
LOGIT_CLAMP = 32.0  # fixed: upstream's image predictor returns the low-resolution logits of clicks within +-32
MASK = 288  # fixed: mask-logit side (the 4x neck level)
NUM_MASKMEM = 7  # conditioning frame and the six most recent spatial memories
MAX_PTRS = 16  # maximum number of object pointers in memory attention
BOX_BUCKET = 16  # fixed: kernels pads 1-16 exemplar boxes to this count (more run without a CUDA graph)
VISUAL = "visual"  # fixed: the text of a boxes-only prompt (upstream Sam3Processor)
UNUSED = (  # checkpoint keys (after `detector_model.`) this port does not load
    "vision_encoder.neck.fpn_layers.3.",  # the 0.5x FPN level (dropped by Sam3Model.forward)
    "text_encoder.text_projection.",  # CLIP's own projection (SAM 3 projects the hidden states)
    "mask_decoder.semantic_projection.",  # semantic segmentation head (not an output here)
    "mask_decoder.pixel_decoder.conv_layers.2.",  # third upsampling stage: only two run for three levels
    "mask_decoder.pixel_decoder.norms.2.",
)


def history_frames(frame: int, n_frames: int) -> tuple[list[int], list[int]]:
    """Collect frame zero, then spatial memories oldest first and object pointers newest first."""
    spatial = [0, *range(max(1, frame - NUM_MASKMEM + 1), frame)]
    pointers = [0, *range(frame - 1, max(0, frame - min(n_frames, MAX_PTRS)), -1)]
    return spatial, pointers


@dataclass(frozen=True)
class Params:
    """Options shared by the image and video runner."""

    cuda_graphs: bool  # replay the kernels detector heads after a prompt bucket repeats
    stream: bool = False
