"""DINOv2 linear-probe variant parameters (torch-free: the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Variant `params`.

    Attributes:
        arch: DINOv2 size, `"vits"`, `"vitb"` or `"vitl"`.
        resize: Test-time resize rule (`fastforks.shared.seg_size.target_size`), `["mmseg", 99999999, 512]`.
        crop: Sliding-window crop side.
        stride: Sliding-window stride.
        cuda_graphs: Replay the ViT-S kernels patch logits for a repeated single full crop.
    """

    arch: str
    resize: tuple[str, int, int]
    crop: int
    stride: int
    cuda_graphs: bool = False
