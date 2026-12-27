"""Fixed-grid CUDA replay for Sapiens and shared Sapiens2 feature extraction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from fastforks.shared.cuda_graphs import TunableImageStage

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.kernels.flash_hacc import Flash64


class SapiensStage(TunableImageStage[torch.Tensor]):
    """Keep resizing, person cropping and prediction decoding outside the fixed-grid network."""

    _flash_probe: Flash64 | None = None

    def _grid(self, image: torch.Tensor) -> torch.Tensor:
        # The first launches may switch the attention accumulator on overflow.
        # Let the existing eager checks finish before recording any kernels.
        if self._flash_probe is not None and self._flash_probe.probe > 0:
            return self._forward_crop(image)
        return self._net(image)


def features(
    backbone: Any,  # noqa: ANN401 - each task owns its checkpoint module
    image: torch.Tensor,
    block: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Get Sapiens2 patch features in channels-last layout, dropping class and storage tokens."""
    patches = backbone.patch_embed.projection(image)
    b, c, h, w = patches.shape
    prefix = torch.cat((backbone.cls_token, backbone.storage_tokens), dim=1)
    tokens = torch.cat((prefix.expand(b, -1, -1), patches.flatten(2).transpose(1, 2)), dim=1)
    del patches
    for layer in backbone.blocks:
        tokens = block(layer, tokens)
    return backbone.ln1(tokens)[:, -h * w :].reshape(b, h, w, c).permute(0, 3, 1, 2)
