"""Reduce global two-channel flow estimates without writing the softmax matrix; local matching without samples."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"expectation2": "pppiii", "local_softmax": "pppiiii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


LOCAL_WARPS = 8  # pixels per block (kLocalWarps)
LOCAL_MAX_RADIUS = 7  # kLocalMaxWindow = (2 * 7 + 1)^2
LOCAL_MAX_CHANNELS = 512


def local_softmax(feature0: torch.Tensor, feature1: torch.Tensor, radius: int) -> torch.Tensor | None:
    """`local_correlation_softmax(feature0, feature1, radius)[0]` (zeros padding) for float32 `[B, C, H, W]` features.

    None where the kernel does not apply (no CUDA, a build without `local_softmax`, other dtype or channel count).
    """
    b, c, h, w = feature0.shape
    if not (
        feature0.is_cuda
        and feature0.dtype == feature1.dtype == torch.float32
        and feature1.shape == feature0.shape
        and c % 128 == 0
        and c <= LOCAL_MAX_CHANNELS
        and 0 < radius <= LOCAL_MAX_RADIUS
    ):
        return None
    library = load(feature0.device)
    if "local_softmax" not in library.symbols:
        return None
    f0, f1 = (t.permute(0, 2, 3, 1).contiguous() for t in (feature0, feature1))
    flow = f0.new_empty((b, 2, h, w))
    grid = ((h * w + LOCAL_WARPS - 1) // LOCAL_WARPS, b, 1)
    library.launch("local_softmax", grid, (32 * LOCAL_WARPS, 1, 1), f0, f1, flow, h, w, c, radius)
    return flow
