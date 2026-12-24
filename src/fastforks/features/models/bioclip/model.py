"""BioCLIP / BioCLIP 2: timm's CLIP ViT walked by `fastforks.shared.libnet.features` (MLX: `mlx.py`)."""

from __future__ import annotations

from fastforks.shared.libnet import features

RUNNERS = {
    "portable": features.Portable,
    "kernels": features.Kernels,
}
