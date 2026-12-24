"""The mmseg CNN classics' variant `params` (no torch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Params"]


@dataclass(frozen=True)
class Params:
    """Variant `params`.

    Attributes:
        arch: Network (`net.build`): `fcn-r101-d8`, `psp-r101-d8`, `aspp-r101-d8`, `sepaspp-r101-d8`, `fcn-hr48`.
        resize: Test-time resize rule (`fastforks.shared.seg_size.target_size`), `["mmseg", 2048, 512]`.
    """

    arch: str
    resize: tuple[str, int, int]
