"""Selective stereo correlation directly from the two fp16 feature maps."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {
    "selective": "ppppiiiiilllllllll",
    "selective_px": "ppppiiiiilllllllll",
    "selective_cl": "ppppiiiiilllllllll",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def volume(left: torch.Tensor, right: torch.Tensor, samples: torch.Tensor, depth: int, groups: int) -> torch.Tensor:
    """Warp and correlate one group at a time, converting the final FP32 mean to half."""
    b, channels, h, w = left.shape
    if (
        min(h, w) <= 1
        or groups < 1
        or channels % groups
        or left.dtype != torch.float16
        or right.shape != left.shape
        or right.dtype != left.dtype
        or right.device != left.device
        or samples.shape != (b, depth, h, w)
        or samples.dtype != torch.float32
        or samples.device != left.device
    ):
        msg = "Expected paired fp16 BCHW features and matching float32 BDHW disparities"
        raise ValueError(msg)
    out = left.new_empty((b, groups, depth, h, w))
    n = channels // groups
    px = n <= 32  # noqa: PLR2004  (one thread per pixel, the warp's channel tree kept in registers)
    # channels-last groups of 4k channels: 8-byte reads of 4 channels (same sums, bit-identical to selective_px)
    cl = (
        px
        and n % 4 == 0
        and all(
            t.stride(1) == 1 and t.data_ptr() % 8 == 0 and not (t.stride(0) % 4 or t.stride(2) % 4 or t.stride(3) % 4)
            for t in (left, right)
        )
    )
    if out.numel():
        load(left.device).launch(
            ("selective_cl" if cl else "selective_px") if px else "selective",
            *linear(out.numel() // groups if px else out.numel() * 32),
            left,
            right,
            samples.contiguous(),
            out,
            groups,
            channels,
            depth,
            h,
            w,
            *left.stride(),
            *right.stride(),
            out.numel() // groups if px else out.numel(),
        )
    return out
