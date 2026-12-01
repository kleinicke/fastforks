"""SegNeXt's variant `params` (no torch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Params"]


@dataclass(frozen=True)
class Params:
    """Variant `params`.

    Attributes:
        arch: Network (`net.ARCHS`): `mscan-t`, `mscan-s`, `mscan-b`, `mscan-l`.
        resize: Test-time resize rule (`fastforks.shared.seg_size.target_size`), `["mmseg", 2048, 512]`.
    """

    arch: str
    resize: tuple[str, int, int]
