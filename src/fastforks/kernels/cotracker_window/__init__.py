"""CoTracker3's correlation windows (`window.cu`).

`window`: 16-byte loads, the same values as `cotracker_corr.window`. `correlate`: window, support GEMM and
interpolation in one pass.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks._core.kernels import cubin_library, linear

# p: pointer, i: int32, l: int64 (must match the extern "C" kernels in window.cu)
SIGNATURES = {"gather8": "pppppiiiil", "correlate": "pppppiiiil"}
_AMD = {"correlate_amd": SIGNATURES["correlate"]}  # window.hip.cu: a wave per window
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES | (_AMD if torch.version.hip else {}))
_WINDOW = 8
_CHANNELS = 128  # fixed: the correlate kernel's feature width (CoTracker3 latent_dim)
_SMS_TARGET = 36 * 16  # fixed: aim for about 16 blocks per SM on a 36-SM GPU
_AMD_WAVES = 2304  # fixed: aim for about 12 per SIMD on an RX 7900 XTX


def window(feat: torch.Tensor, frames: torch.Tensor, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`cotracker_corr.window` (inputs as it checks them); None if unavailable or the channels are not 8-aligned."""
    time, height, width, channels = feat.shape
    feat = feat.contiguous()
    if channels % 8 or feat.data_ptr() % 16:
        return None
    try:
        lib = load(feat.device)
    except KernelUnavailableError:
        return None
    out = feat.new_empty((*frames.shape, _WINDOW, _WINDOW, channels))
    fraction = torch.empty_like(coords, memory_format=torch.contiguous_format)
    count = out.numel() // 8
    if count:
        lib.launch(
            "gather8", *linear(count), feat, frames.contiguous(), coords.contiguous(), out, fraction,
            time, height, width, channels, count,
        )  # fmt: skip
    return out, fraction


def correlate(
    feat: torch.Tensor, frames: torch.Tensor, coords: torch.Tensor, support: torch.Tensor, out: torch.Tensor
) -> bool:
    """Write `interpolate(window(feat, frames, coords) @ support)` into the rows `out` `[N * S, >= 2401]`.

    `frames` `[N, S]`, `coords` `[N, S, 2]` float32, `support` `[N, 128, 49]` fp16. Not bit-equal to the three-step
    path: the tensor-core sums round to fp16 like the matmul's, in another order. False if unavailable.
    """
    time, height, width, channels = feat.shape
    n, s = frames.shape
    feat, support = feat.contiguous(), support.contiguous()
    if channels != _CHANNELS or support.shape != (n, channels, 49) or feat.data_ptr() % 16 or out.stride(1) != 1:
        return False
    try:
        lib = load(feat.device)
    except KernelUnavailableError:
        return False
    if n and s:
        name, waves, threads = "correlate", 2 * _SMS_TARGET, 128
        if torch.version.hip:
            name, waves, threads = "correlate_amd", _AMD_WAVES, 32
            support = support.transpose(1, 2).contiguous()
        chunks = min(s, max(1, waves // n))
        lib.launch(
            name, (n, chunks, 1), (threads, 1, 1), feat, frames.contiguous(), coords.contiguous(), support, out,
            time, height, width, s, out.stride(0),
        )  # fmt: skip
    return True
