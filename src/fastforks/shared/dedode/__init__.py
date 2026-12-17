"""DeDoDe (Parskatt/DeDoDe, vendored in `net/`): encoders, refiners, detector, descriptor and inference helpers.

The VGG-BN encoders, the convolutional refiners, the detector and descriptor networks, keypoint sampling, descriptor
sampling and dual-softmax matching. Used by the `dedode` (DeDoDe v2) and `loma` (DaD detector + DeDoDe descriptor)
matching families.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from fastforks._core.errors import OptionsError

_DINO_PATCH = 14

__all__ = [
    "DESCRIPTOR_B",
    "DESCRIPTOR_G",
    "DETECTOR_L",
    "DETECTOR_S",
    "VGG",
    "VGG11_BN",
    "VGG19_BN",
    "ConvRefiner",
    "Decoder",
    "Descriptor",
    "Detector",
    "VGGDINOv2",
    "autocast",
    "describe_keypoints",
    "dual_softmax_match",
    "get_grid",
    "sample_keypoints",
    "validate_sizes",
    "vgg_bn_features",
]


# lazy: the PyTorch networks import torch, and `fastforks.shared.dedode.mlx` (torch-free) lives in this package
def __getattr__(name: str) -> Any:  # noqa: ANN401 - the named object
    if name in __all__:
        return getattr(import_module(".net.dedode", __name__), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def validate_sizes(*, size: int, dino: bool, detector_side: int, max_keypoints: int) -> None:
    """Check the PyTorch descriptor grid and the largest possible detector map before loading weights."""
    if dino and size % _DINO_PATCH:
        msg = f"The DINOv2 descriptor requires size to be a multiple of {_DINO_PATCH}, got {size}"
        raise OptionsError(msg)
    if max_keypoints > detector_side**2:
        msg = f"max_keypoints={max_keypoints} exceeds the {detector_side} x {detector_side} detector grid"
        raise OptionsError(msg)
