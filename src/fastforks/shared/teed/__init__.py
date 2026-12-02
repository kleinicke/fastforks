"""TEED (Soria et al., ICCV 2023 workshops): the network and the soft-edge map of its four outputs.

`edge_map` is controlnet_aux's `TEEDdetector` / `AnylineDetector` post-processing in float before `safe_step`: the
outputs resized to the input size (bilinear) and the sigmoid of their mean.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = ["TED", "edge_map"]  # lazily: the MLX network (`mlx_net`) imports this package without torch


def __getattr__(name: str) -> Any:  # noqa: ANN401 - TED
    if name == "TED":
        from .net import TED  # noqa: PLC0415 - imports torch

        return TED
    raise AttributeError(name)


def edge_map(outputs: list[torch.Tensor]) -> torch.Tensor:
    """TED's four outputs `[B, 1, h, w]` (the first three at the input size) -> the map `[B, h, w]` in `[0, 1]`."""
    import torch.nn.functional as F  # noqa: PLC0415 - imports torch

    size = outputs[0].shape[-2:]
    acc = outputs[0][:, 0].float()
    for out in outputs[1:]:
        e = out.float()
        acc = acc + (e if e.shape[-2:] == size else F.interpolate(e, size, mode="bilinear", align_corners=False))[:, 0]
    return (acc / len(outputs)).sigmoid()
