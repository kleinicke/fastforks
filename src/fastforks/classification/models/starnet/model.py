"""StarNet: optimised as a CNN (its timm `Block` name also occurs in ViTs)."""

from __future__ import annotations

from fastforks.shared import libnet


class Portable(libnet.Portable):
    """Plain PyTorch with BatchNorm folded."""

    family = "cnn"


RUNNERS = {"portable": Portable, "kernels": libnet.CNNKernels, "portable_mlx": libnet.Mlx}
