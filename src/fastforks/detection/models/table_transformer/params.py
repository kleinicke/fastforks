"""Table Transformer's parameters and constants (torch-free)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["LN_EPS", "POS_TEMPERATURE", "Arch", "Params", "resized_size"]

POS_TEMPERATURE = 10000.0  # fixed: DETR `PositionEmbeddingSine`
LN_EPS = 1e-5  # fixed: `nn.LayerNorm` default


@dataclass(frozen=True)
class Arch:
    """Network shape (card `[params]` + variant `params`)."""

    d_model: int
    heads: int
    enc_layers: int
    dec_layers: int
    ffn: int
    num_queries: int
    num_classes: int  # object classes; the head has one more output (no object)


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    resize_max: int  # longest edge after resizing (`MaxResize`)
    score_threshold: float  # option: minimum class score
    max_detections: int  # option: detections per image
    cuda_graphs: bool  # option: replay on measured Linux CUDA workloads


def resized_size(h: int, w: int, longest: int) -> tuple[int, int]:
    """TATR `MaxResize`: `(round(scale * h), round(scale * w))` with `scale = longest / max(h, w)` (Python rounding)."""
    scale = longest / max(h, w)
    return int(round(scale * h)), int(round(scale * w))  # noqa: RUF046 - `round` of a float is already an int
