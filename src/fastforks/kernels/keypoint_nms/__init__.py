"""XFeat: threshold and local maximum selection for detection, inference BatchNorm + ReLU."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {"maxima": "ppiiifl", "bn_relu": "ppplil"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def maxima(image: torch.Tensor, threshold: float, radius: int) -> torch.Tensor:
    """Return the boolean mask of all local maxima strictly above the threshold."""
    if image.dtype != torch.float32:
        msg = "Expected a float32 score map"
        raise ValueError(msg)
    x = image.contiguous()
    out = torch.empty_like(x, dtype=torch.bool)
    load(x.device).launch("maxima", *linear(x.numel()), x, out, *x.shape[-2:], radius, threshold, x.numel())
    return out


class BnRelu:
    """`x = relu((x - mean) * invstd)` per channel, in place; one per model (a prepared, non-thread-safe launch)."""

    def __init__(self, device: torch.device) -> None:
        """Prepare the launch on `device`."""
        self._launch = load(device).prepare("bn_relu")

    def __call__(self, x: torch.Tensor, mean: torch.Tensor, invstd: torch.Tensor) -> bool:
        """Apply in place; False (x unchanged) where the layout does not fit."""
        plane = x.shape[-2] * x.shape[-1]
        if (
            not x.is_cuda
            or x.dtype != torch.float32
            or not x.is_contiguous()
            or plane % 4
            or x.data_ptr() % 16
            or mean.numel() != x.shape[1]
            or invstd.numel() != x.shape[1]
        ):
            return False
        count = x.numel() // 4
        if count:
            self._launch(*linear(count), x, mean, invstd, plane // 4, x.shape[1], count)
        return True
