"""BioCLIP / BioCLIP 2: timm's CLIP ViT walked by `fastforks.shared.libnet.features` (MLX: `mlx.py`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.shared.libnet import features

if TYPE_CHECKING:
    from fastforks.features._runner import Context


class Kernels(features.TowerKernels):
    """BioCLIP 2 is sensitive to FP16 accumulation on short patch grids."""

    def __init__(self, ctx: Context) -> None:
        """Keep FP32 sums through the pretrained patch count, including streamed and intermediate features."""
        super().__init__(ctx)
        if ctx.variant.ref == "bioclip-2@1":
            self._fp32_area = self.net.patch_embed.num_patches * self.patch**2


RUNNERS = {
    "portable": features.Portable,
    "kernels": Kernels,
}
