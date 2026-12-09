"""Selective stereo correlation directly from the two fp16 feature maps; the warped feature error (`warp_sub`)."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {
    "selective": "ppppiiiiilllllllll",
    "selective_px": "ppppiiiiilllllllll",
    "selective_cl": "ppppiiiiilllllllll",
    "warp_sub": "ppppiiiil",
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


def _cl8(t: torch.Tensor) -> bool:
    return t.dtype == torch.float16 and t.is_contiguous(memory_format=torch.channels_last) and t.data_ptr() % 16 == 0


def warp_sub(
    right: torch.Tensor, left: torch.Tensor, disp: torch.Tensor, out: torch.Tensor | None = None, c0: int = 0
) -> torch.Tensor | None:
    """`warp(right, disp) - left` as fp16 (border-padded bilinear warp by the disparity, fp32 maths).

    Written into `out[:, c0 : c0 + C]` (a channels-last fp16 buffer) or a new channels-last tensor.
    right / left: fp16 channels-last `[B, C, H, W]`, C % 8 == 0; disp: `[B, 1, H, W]`. Returns None when the
    layout does not fit (the caller keeps its PyTorch path).
    """
    b, c, h, w = left.shape
    dst = torch.empty_like(left, memory_format=torch.channels_last) if out is None else out
    if (
        c % 8
        or min(h, w) <= 1
        or right.shape != left.shape
        or disp.shape != (b, 1, h, w)
        or not (_cl8(right) and _cl8(left) and _cl8(dst))
        or dst.shape[0] != b
        or dst.shape[2:] != (h, w)
        or c0 % 8
        or c0 + c > dst.shape[1]
        or right.device != left.device
    ):
        return None
    if left.numel():
        load(left.device).launch(
            "warp_sub", *linear(left.numel() // 8), right, left, disp.float().contiguous(), dst.data_ptr() + 2 * c0,
            dst.shape[1], c, h, w, left.numel() // 8,
        )  # fmt: skip
    return dst
