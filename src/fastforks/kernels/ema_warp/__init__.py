"""Bilinear border warps by pixel-flow fields, and the coarse-to-fine flow blocks of frame interpolation around them."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fastforks._core.kernels import cubin_library

if TYPE_CHECKING:
    from collections.abc import Sequence

SIGNATURES = {"warp_f16": "ppppiiiillllllllil", "warp_f32": "ppppiiiillllllllil"}
SIGNATURES["warp_f16x4"] = SIGNATURES["warp_f16"]
SIGNATURES.update(dict.fromkeys(("warp_write_f16", "warp_write_f32", "warp_write_f16x4"), "ppp" + "i" * 6 + "l" * 11))
SIGNATURES.update(dict.fromkeys(("flow_input1", "flow_input2"), "p" * 7 + "i" * 8))
SIGNATURES.update(flow_prediction="ppiii", flow_blend="p" * 7 + "i" * 7)
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def _packed(*views: torch.Tensor) -> bool:
    return all(
        x.dtype == torch.float16
        and x.stride(1) == 1
        and x.data_ptr() % 8 == 0
        and not any(x.stride(i) % 4 for i in (0, 2, 3))
        for x in views
    )


def _sample(
    first: torch.Tensor, second: torch.Tensor, flow: torch.Tensor, dest: torch.Tensor, right_offset: int
) -> None:
    n, c, h, w = first.shape
    if (
        min(n, c, h, w) < 1
        or w * c >= 2**32
        or second.shape != first.shape
        or second.stride() != first.stride()
        or first.dtype not in {torch.float16, torch.float32}
        or second.dtype != first.dtype
        or flow.shape != (n, 4, h, w)
        or flow.dtype != torch.float32
        or first.device != second.device
        or first.device != flow.device
    ):
        msg = "Expected matching strided FP16/FP32 frames and an FP32 pair of pixel-flow fields on the same device"
        raise ValueError(msg)
    symbol = "warp_f16" if first.dtype == torch.float16 else "warp_f32"
    threads = 256
    packed = c % 4 == 0 and right_offset % 4 == 0 and _packed(first, second, dest)
    pack = 4 if packed else 1
    if packed:
        symbol = "warp_f16x4"
    grid = ((w * (c // pack) + threads - 1) // threads, min(h, 65535), min(n * 2, 65535))
    load(first.device).launch(
        symbol,
        grid,
        (threads, 1, 1),
        first,
        second,
        flow,
        dest,
        n,
        c,
        h,
        w,
        *first.stride(),
        *flow.stride(),
        dest.stride(3),
        right_offset,
    )


def batch(first: torch.Tensor, second: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Both warps as one channels-last batch `[2N, C, H, W]`: `first` at flow channels 0-1, then `second` at 2-3.

    Bilinear, border, align-corners grid: pixel `(x, y)` reads `(x + flow_x, y + flow_y)` clipped to the image,
    accumulated in float32 and stored in the frames' dtype.
    """
    n, c, h, w = first.shape
    out = torch.empty((n * 2, c, h, w), dtype=first.dtype, device=first.device, memory_format=torch.channels_last)
    _sample(first, second, flow, out, first.numel())
    return out


def pair(first: torch.Tensor, second: torch.Tensor, flow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp both frames, accumulating in float32 and storing in their native dtype in channels-last order."""
    out = batch(first, second, flow)
    return out[: first.shape[0]], out[first.shape[0] :]


def write_rows(image: torch.Tensor, flow: torch.Tensor, out: torch.Tensor, y0: int = 0) -> None:
    """Sample a half or float image directly into a channels-last half destination, starting at row y0."""
    n, c, h, w = image.shape
    rows = out.shape[-2]
    if (
        min(n, c, h, w) < 1
        or w * c >= 2**32
        or not image.is_cuda
        or flow.dtype != torch.float32
        or out.dtype != torch.float16
        or image.dtype not in {torch.float16, torch.float32}
        or flow.shape != (n, 2, h, w)
        or out.shape != (n, c, rows, w)
        or image.device != flow.device
        or image.device != out.device
        or not (0 <= y0 < y0 + rows <= h)
        or out.stride(1) != 1
    ):
        msg = "Expected a CUDA pixel-flow field and matching FP16 output rows in channels-last layout"
        raise ValueError(msg)
    symbol = "warp_write_f16" if image.dtype == torch.float16 else "warp_write_f32"
    packed = c % 4 == 0 and _packed(image, out)
    pack = 4 if packed else 1
    if packed:
        symbol = "warp_write_f16x4"
    load(image.device).launch(
        symbol,
        ((w * (c // pack) + 255) // 256, min(rows, 65535), min(n, 65535)),
        (256, 1, 1),
        image,
        flow,
        out,
        n,
        c,
        h,
        w,
        y0,
        rows,
        *image.stride(),
        *flow.stride(),
        out.stride(0),
        out.stride(2),
        out.stride(3),
    )


def stack(inputs: tuple[torch.Tensor, ...], features: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Write the U-Net activations and two sampled feature maps directly into the convolution input."""
    n, c, h, w = features.shape
    batch = n // 2
    if n % 2 or not inputs or any(x.shape[0] != batch or x.shape[2:] != (h, w) for x in inputs):
        msg = "Expected a pair of feature batches and matching U-Net activations"
        raise ValueError(msg)
    prefix = sum(x.shape[1] for x in inputs)
    out = torch.empty(
        (batch, prefix + 2 * c, h, w), dtype=features.dtype, device=features.device, memory_format=torch.channels_last
    )
    if len(inputs) == 1:
        out[:, :prefix].copy_(inputs[0])
    else:  # cat then one strided copy: `cat(..., out=out[:, :prefix])` is 2.5x slower into the channel slice
        out[:, :prefix].copy_(torch.cat([x.to(out.dtype) for x in inputs], 1))
    _sample(features[:batch], features[batch:], flow, out[:, prefix:], c)
    return out


Prediction = tuple[torch.Tensor, int]  # `flow_prediction`'s map and the scale of its block
_CL = torch.channels_last
_PARITY = 4 * 4 * 13  # channels of the last layer's parity conv: 4 parities, a 2x pixel shuffle, 13 values


def _launch(device: torch.device, symbol: str, size: tuple[int, int, int], *args: torch.Tensor | float | None) -> None:
    """One thread per output pixel of `size` (n, h, w)."""
    n, h, w = size
    load(device).launch(symbol, (-(-w // 256), h, min(n, 65535)), (256, 1, 1), *args)


def _maps(frames: torch.Tensor, predictions: Sequence[Prediction]) -> tuple[list[torch.Tensor | None], list[int]]:
    """The predictions' maps and log2 scales, newest first, filled up to four."""
    n, _, h, w = frames.shape
    maps, shifts = [], []
    for y, s in reversed(predictions):
        if s & (s - 1) or not _aligned(y, frames.device) or y.shape != (n // 2, 16, h // s, w // s):
            msg = "Expected channels-last FP16 predictions [N, 16, H / s, W / s] of blocks at power-of-two scales s"
            raise ValueError(msg)
        maps.append(y)
        shifts.append(s.bit_length() - 1)
    empty = 4 - len(maps)
    return [*maps, *[None] * empty], [*shifts, *[0] * empty]


def _aligned(x: torch.Tensor, device: torch.device) -> bool:
    """Whether the kernels can read `x` in 16-byte packs: float16 channels-last on `device`."""
    fits = x.dtype == torch.float16 and x.device == device and x.is_contiguous(memory_format=_CL)
    return fits and x.data_ptr() % 16 == 0


def _check_frames(frames: torch.Tensor, scale: int, predictions: Sequence[Prediction], most: int) -> None:
    n, c, h, w = frames.shape
    if (
        not frames.is_cuda
        or not _aligned(frames, frames.device)
        or n < 2  # noqa: PLR2004 - one frame per side
        or n % 2
        or c != 8  # noqa: PLR2004 - the kernels' pixel
        or min(h, w) < 1
        or h % scale
        or w % scale
        or len(predictions) > most
    ):
        msg = (
            f"Expected channels-last FP16 frames [2N, 8, H, W] at a multiple of {scale} and at most {most} predictions"
        )
        raise ValueError(msg)


def flow_input(frames: torch.Tensor, time: torch.Tensor, predictions: Sequence[Prediction], scale: int) -> torch.Tensor:
    """The input `[N, 32, H / scale, W / scale]` of a coarse-to-fine flow block (RIFE's IFBlock), in one pass.

    Args:
        frames: Channels-last float16 `[2N, 8, H, W]`, the first frames before the second ones: 7 lanes of image and
            features, the last lane is not read.
        time: Float16 `[N, 1, 1, 1]`.
        predictions: `flow_prediction` of the blocks before, coarse to fine, each with its scale (at most four).
        scale: The block's downscale factor, a power of two.

    Returns:
        Channels-last float16 lanes: 0-6 the first frame warped by the flow so far (the scaled, bilinearly upsampled
        predictions summed in float32), 7 the time, 8-14 the second frame, 15 the last prediction's mask, 16-23 its
        features, 24-27 the flow in units of `scale`, zeros; all bilinearly downscaled by `scale`. Without predictions
        only lanes 0-15, not warped, with a zero mask.

    Raises:
        ValueError: A tensor has another layout, or a scale is not a power of two that divides the image.
    """
    _check_frames(frames, scale, predictions, 4)
    n, _, h, w = frames.shape
    if scale & (scale - 1) or time.shape != (n // 2, 1, 1, 1) or time.dtype != torch.float16:
        msg = "Expected a power-of-two scale and an FP16 time [N, 1, 1, 1]"
        raise ValueError(msg)
    maps, shifts = _maps(frames, predictions)
    size = (n // 2, h // scale, w // scale)
    out = torch.empty(
        (size[0], 32 if predictions else 16, *size[1:]), dtype=torch.float16, device=frames.device, memory_format=_CL
    )
    symbol = "flow_input1" if scale == 1 else "flow_input2"
    shift = scale.bit_length() - 1
    _launch(frames.device, symbol, size, frames, time.contiguous(), out, *maps, n // 2, h, w, shift, *shifts)
    return out


def flow_prediction(z: torch.Tensor) -> torch.Tensor:
    """A block's prediction `[N, 16, 4H, 4W]` from the parity conv `z` `[N, 208, H + 1, W + 1]` of its last layer.

    The layer is a stride-2 4x4 transposed conv to 52 channels (`shared.up_deconv.parity_weight`, its bias already
    added) and `PixelShuffle(2)`. Lanes: flow (4), mask, features (8), zeros.

    Raises:
        ValueError: `z` is not such a channels-last float16 map.
    """
    if not z.is_cuda or not _aligned(z, z.device) or z.shape[1] != _PARITY or min(z.shape[2:]) < 2:  # noqa: PLR2004
        msg = "Expected a channels-last FP16 parity conv output [N, 208, H + 1, W + 1]"
        raise ValueError(msg)
    n, _, h1, w1 = z.shape
    size = (n, 4 * (h1 - 1), 4 * (w1 - 1))
    out = torch.empty((n, 16, *size[1:]), dtype=z.dtype, device=z.device, memory_format=_CL)
    _launch(z.device, "flow_prediction", size, z, out, *size)
    return out


def flow_blend(frames: torch.Tensor, z: torch.Tensor, predictions: Sequence[Prediction]) -> torch.Tensor:
    """The interpolated frame `[N, 3, H, W]` (NCHW, float16) after the last, full-resolution flow block.

    Its flow (the block's own from `z`, `flow_prediction`'s input, plus the earlier `predictions`) warps lanes 0-2 of
    `frames` (`flow_input`), and the sigmoid of its mask weights the first frame against the second.

    Raises:
        ValueError: A tensor has another layout.
    """
    _check_frames(frames, 4, predictions, 4)
    n, _, h, w = frames.shape
    if not _aligned(z, frames.device) or z.shape != (n // 2, _PARITY, h // 4 + 1, w // 4 + 1):
        msg = "Expected the channels-last FP16 parity conv output of a block at full resolution"
        raise ValueError(msg)
    maps, shifts = _maps(frames, predictions)
    out = torch.empty((n // 2, 3, h, w), dtype=torch.float16, device=frames.device)
    _launch(frames.device, "flow_blend", (n // 2, h, w), frames, z, out, *maps, n // 2, h, w, *shifts)
    return out
