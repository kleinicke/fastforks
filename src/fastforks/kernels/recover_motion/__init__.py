"""ReCoVEr's constant correlation response and flow channels in a single output."""

from pathlib import Path
from typing import Protocol

import torch

from fastforks._core.kernels import cubin_library, linear

_MOTION_CHANNELS = 126
_TILE = 5
DWLN_CHANNELS = 768

SIGNATURES = {"pack": "ppppiilllll"} | {f"dwln7_{t}": "ppppppiiif" for t in (8, 16, 32)}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


class LayerNormLike(Protocol):
    """A LayerNorm's parameters (`nn.LayerNorm`, or a ConvNeXt block's own)."""

    @property
    def weight(self) -> torch.Tensor: ...  # noqa: D102
    @property
    def bias(self) -> torch.Tensor: ...  # noqa: D102
    @property
    def eps(self) -> float: ...  # noqa: D102


def pack(motion: torch.Tensor, tile: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Add the 5x5 bias tile, rectify and append the flow field as channels-last fp16."""
    b, channels, h, w = motion.shape
    if (
        channels != _MOTION_CHANNELS
        or min(h, w) < _TILE
        or tile.shape != (1, channels, _TILE, _TILE)
        or flow.shape != (b, 2, h, w)
        or any(t.dtype != torch.float16 or t.device != motion.device for t in (motion, tile, flow))
    ):
        msg = "Expected 126 motion channels, a 5x5 bias tile and a two-channel fp16 flow"
        raise ValueError(msg)
    out = torch.empty((b, 128, h, w), device=motion.device, dtype=motion.dtype, memory_format=torch.channels_last)
    cl = torch.channels_last
    load(motion.device).launch(
        "pack",
        *linear(out.numel()),
        motion.contiguous(memory_format=cl),
        tile.contiguous(memory_format=cl),
        flow,
        out,
        h,
        w,
        *flow.stride(),
        out.numel(),
    )
    return out


def dwconv7_layer_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, norm: LayerNormLike, tile: int | None = None
) -> torch.Tensor:
    """`layer_norm(conv2d(x, w, bias, padding=3, groups=C).permute(0, 2, 3, 1))` of a ConvNeXt block in one kernel.

    `x` channels-last fp16 `[B, C, H, W]` (C % 32 == 0, C <= 768), `weight` fp32 `[49, C]` (the 7 x 7 taps), `bias`,
    `norm.weight`, `norm.bias` fp16 `[C]`. Returns the normalized `[B, H, W, C]` fp16 (rows contiguous).
    """
    b, c, h, w = x.shape
    if (
        c % 32
        or c > DWLN_CHANNELS
        or not x.is_contiguous(memory_format=torch.channels_last)
        or weight.shape != (49, c)
        or weight.dtype != torch.float32
        or any(t.shape != (c,) or t.dtype != torch.float16 for t in (bias, norm.weight, norm.bias))
        or x.dtype != torch.float16
    ):
        msg = f"Expected channels-last fp16 [B, C, H, W] with C % 32 == 0 and C <= {DWLN_CHANNELS}, fp32 [49, C] taps"
        raise ValueError(msg)
    tile = tile or (8 if c <= 384 else 32)  # noqa: PLR2004 - measured, RTX 5060 Ti
    out = torch.empty((b, h, w, c), device=x.device, dtype=x.dtype)
    load(x.device).launch(
        f"dwln7_{tile}",
        (b * h * ((w + tile - 1) // tile), 1, 1),
        (c // 2, 1, 1),
        x,
        weight,
        bias,
        norm.weight,
        norm.bias,
        out,
        h,
        w,
        c,
        float(norm.eps),
        smem=tile * c * 2,
    )
    return out
