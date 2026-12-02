"""PP-OCRv6 parameters and the character dictionary (torch-free: the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class Params:
    """Card `[options]`.

    Attributes:
        box_threshold: Minimum mean detector score inside a box (PaddleX `text_det_box_thresh`).
        unclip_ratio: Box growth (PaddleX `text_det_unclip_ratio`): offset = area * ratio / perimeter.
    """

    box_threshold: float
    unclip_ratio: float


def dictionary(config: Path) -> list[str]:
    """The `character_dict` of a model's `inference.yml` (one single-character entry per line, plain or quoted)."""
    lines = config.read_text(encoding="utf-8").split("\n")  # not splitlines: U+0085 / U+2028 may be characters
    start = lines.index("  character_dict:") + 1
    chars = []
    for line in lines[start:]:
        if not line.startswith("  - "):
            break
        v = line[4:]
        chars.append(v[1:-1].replace("''", "'") if v.startswith("'") else v)
    return chars
