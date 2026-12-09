"""Cas-GwcNet's sampled cost volume with vectorised group loads (`volume.cu`), the same values as `cfnet_volume`."""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks._core.kernels import cubin_library, linear

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernel in volume.cu)
SIGNATURES = {"cascade_half": "ppppppiiiiiilllllfff"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def cascade(
    features: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor],
    samples: torch.Tensor,
    groups: int,
    scale: float,
) -> torch.Tensor | None:
    """`cfnet_volume.cascade` (inputs as it checks them); None if unavailable or a group is not 8 channels wide."""
    lg, _, left, _ = features
    b, cc, h, w = left.shape
    cg = 0 if lg is None else lg.shape[1]
    if groups and cg != 8 * groups:
        return None
    try:
        lib = load(left.device)
    except KernelUnavailableError:
        return None
    d = samples.shape[1]
    samples = samples.expand(b, d, h, w)
    out = torch.empty(
        (b, groups + 2 * cc, d, h, w), device=left.device, dtype=left.dtype, memory_format=torch.channels_last_3d
    )
    planes = [x.contiguous(memory_format=torch.channels_last) if x is not None else None for x in features]
    if any(x is not None and x.data_ptr() % 16 for x in planes[:2]):  # the 16-byte group loads
        return None
    total = b * h * w * out.shape[1]  # one thread per pixel and channel
    lib.launch(
        "cascade_half", *linear(total, 256), *planes, samples, out,
        groups, cg, cc, d, h, w, *samples.stride(), total, 2 / (h - 1), 2 / (w - 1), scale
    )  # fmt: skip
    return out
