"""PP-OCRv5 parameters (torch-free: the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + `[options]`.

    Attributes:
        server: Server networks (PP-HGNetV2) instead of the mobile ones (PP-LCNetV3).
        box_threshold: Minimum mean detector score inside a box (PaddleX `text_det_box_thresh`).
        unclip_ratio: Box growth (PaddleX `text_det_unclip_ratio`): offset = area * ratio / perimeter.
    """

    server: bool
    box_threshold: float
    unclip_ratio: float
