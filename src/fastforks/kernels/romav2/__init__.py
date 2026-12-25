"""RoMa v1 and v2 kernels (`romav2_kernels.cu`): the refiners' inputs with their local correlation.

Local correlation without the sampled window tensor: one warp per pixel (blockDim 256 = 8 pixels), the (2R+2)^2 fp32
dot products of the integer window around the warped position, combined with the shared bilinear weights (zeros
outside, as `grid_sample`). `refiner_input` also writes the two feature maps of a refiner's input in that pass.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

PIXELS_PER_BLOCK = 8
LOCAL_CORR = {(192, 3): "romav2_local_corr_c192_r3", (48, 1): "romav2_local_corr_c48_r1"}  # (C, radius) -> kernel

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernels in romav2_kernels.cu)
ROMA_CORR = {(c, r): f"roma_local_corr_c{c}_r{r}" for c, r in ((512, 7), (512, 3), (256, 2))}
REFINER_INPUT = {(c, r): f"refiner_input_c{c}_r{r}" for c, r in (*LOCAL_CORR, *ROMA_CORR)}
SIGNATURES = (
    dict.fromkeys((*LOCAL_CORR.values(), *ROMA_CORR.values()), "ppppiiif")
    | dict.fromkeys(REFINER_INPUT.values(), "ppppiiiiif")
    | {"refiner_sample": "ppppiiiii"}
)

load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def refiner_input(  # noqa: PLR0913, PLR0917 - a refiner's input
    left: torch.Tensor, right: torch.Tensor, warp: torch.Tensor, emb: torch.Tensor, radius: int | None, width: int
) -> torch.Tensor:
    """A refiner's fp16 input `[B, width, H, W]` (channels-last) in one pass, without fp32 maps.

    `left`, `right` sampled at `warp` (bilinear, zeros outside), `emb`, the correlation window of `radius`, zeros.
    `left`, `right`: fp16 `[B, H, W, C]`; `warp`: fp32 `[B, H, W, 2]`; `emb`: `[B, E, H, W]`; `width`: even (the
    windowed kernels write two channels at once).
    """
    b, h, w, c = left.shape
    window = 2 * c + emb.shape[1]
    out = torch.empty((b, width, h, w), dtype=torch.float16, device=left.device, memory_format=torch.channels_last)
    out[:, 2 * c : window] = emb
    end = window + ((2 * radius + 1) ** 2 if radius else 0)
    if end < width:
        out[:, end:] = 0
    warp, k = warp.contiguous(), load(left.device)
    if radius:
        maps = left.contiguous(), right.contiguous()
        grid = (-(-b * h * w // PIXELS_PER_BLOCK), 1, 1)
        k.launch(REFINER_INPUT[c, radius], grid, (256, 1, 1), *maps, warp, out, b, h, w, width, window, 1 / c**0.5)
        return out
    step = left.stride(2)  # a map may be the first channels of a wider one
    dense = (h * w * step, w * step, step, 1)
    if any(x.stride()[b == 1 :] != dense[b == 1 :] for x in (left, right)):
        left, right, step = left.contiguous(), right.contiguous(), c
    rows = 512 // c  # pixels per block, one thread per channel
    k.launch(
        "refiner_sample", (-(-b * h * w // rows), 1, 1), (c, rows, 1), left, right, warp, out, b, h, w, step, width
    )
    return out


def correlate_roma1(
    feature0: torch.Tensor, feature1: torch.Tensor, local_radius: int, warp: torch.Tensor
) -> torch.Tensor:
    """RoMa v1 window correlations with the reference fp16 rounding of the normalized left feature."""
    left, right, radius = feature0, feature1, local_radius
    b, c, h, w = left.shape
    name = ROMA_CORR.get((c, radius))
    if name is None:
        msg = f"RoMa v1 CUDA correlation does not support {c} channels with radius {radius}"
        raise ValueError(msg)
    if (
        right.shape != left.shape
        or warp.shape != (b, h, w, 2)
        or right.device != left.device
        or warp.device != left.device
    ):
        msg = "RoMa v1 CUDA correlation needs matching feature and warp dimensions on one device"
        raise ValueError(msg)
    # grid_sample promotes to float32 with the float32 warp. The left scaling
    # occurs before this promotion and rounds once in the original feature dtype.
    left = (left / c**0.5).permute(0, 2, 3, 1).float().contiguous()
    right = right.permute(0, 2, 3, 1).float().contiguous()
    out = left.new_empty(b, h, w, (2 * radius + 1) ** 2)
    if not out.numel():
        return out.permute(0, 3, 1, 2)
    load(left.device).launch(
        name,
        (-(-b * h * w // PIXELS_PER_BLOCK), 1, 1),
        (256, 1, 1),
        left,
        right,
        warp.float().contiguous(),
        out,
        b,
        h,
        w,
        1.0,
    )
    return out.permute(0, 3, 1, 2)
