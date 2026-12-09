"""Fused residual add + row LayerNorm through the window layout of Swin / Hiera / ViTDet blocks.

`add_layer_norm` un-partitions a windowed attention output, adds the residual and normalises in one pass;
`layer_norm_windows` normalises straight into the zero-padded windows (`window_partition(layer_norm(x))`). fp16 maps,
fp32 statistics and affine parameters; bit-equal to the separate fp16 add, layout copies and `sr_norm.layer_norm`.
"""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {f"window_norm{width}_v{vectors}": "pppppplifiiiii" for width in (4, 8) for vectors in (1, 2, 4, 8)}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

Norm = tuple[torch.Tensor, torch.Tensor, float]  # fp32 weight, fp32 bias, eps


def supported(channels: int) -> bool:
    """Whether four or eight half values per thread cover the channel width (as `sr_norm.supported`)."""
    return channels > 0 and channels % 4 == 0 and channels <= (2048 if channels % 8 == 0 else 1024)


def _plan(channels: int, width: int) -> tuple[int, int]:
    """Threads per row (a power of two up to a warp) and vectors per thread."""
    group = 1
    while group < 32 and group * width < channels:  # noqa: PLR2004 - warp size
        group *= 2
    return group, next(vectors for vectors in (1, 2, 4, 8) if group * width * vectors >= channels)


def _check(x: torch.Tensor, norm: Norm, *others: torch.Tensor | None) -> None:
    channels = x.shape[-1] if x.ndim else 0
    width = 8 if channels % 8 == 0 else 4
    if (
        x.ndim != 4  # noqa: PLR2004 - [B, H, W, C]
        or not supported(channels)
        or not x.is_cuda
        or any(
            t.dtype != torch.float16 or t.device != x.device or not t.is_contiguous() or t.data_ptr() % (2 * width)
            for t in (x, *others)
            if t is not None
        )
        or any(
            t.shape != (channels,) or t.dtype != torch.float32 or t.device != x.device or not t.is_contiguous()
            for t in norm[:2]
        )
    ):
        msg = "Expected aligned contiguous CUDA fp16 [B, H, W, C] maps and same-device fp32 LayerNorm affine parameters"
        raise ValueError(msg)


def windows_shape(x: torch.Tensor, ws: int) -> tuple[int, int, int, int]:
    """`window_partition`'s output shape for a `[B, H, W, C]` map (zero padding to multiples of `ws`)."""
    b, h, w, c = x.shape
    return b * -(-h // ws) * -(-w // ws), ws, ws, c


def _launch(x: torch.Tensor, r: torch.Tensor | None, norm: Norm, outs: tuple, window: tuple[int, int]) -> None:
    """`outs`: the sum (or None) and the normed map; `window`: size, flags (bit 0 `r`, bit 1 `y` window-ordered)."""
    _, h, w, channels = x.shape
    width = 8 if channels % 8 == 0 else 4
    rows = x.numel() // channels
    if rows == 0:
        return
    group, vectors = _plan(channels, width)
    s, y = outs
    weight, bias, eps = norm
    grid = ((rows * group + 255) // 256, 1, 1)
    args = (x, 0 if r is None else r, weight, bias, 0 if s is None else s, y, rows, channels, eps, group)
    load(x.device).launch(f"window_norm{width}_v{vectors}", grid, (256, 1, 1), *args, h, w, *window)


def add_layer_norm(
    x: torch.Tensor, r: torch.Tensor, norm: Norm, *, window: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """`s = x + r` (fp16) and `layer_norm(s)` in one pass; both `[B, H, W, C]` like `x`.

    `window` > 0: `r` is window-ordered, `[B * windows, window, window, C]` of the zero-padded map, as the attention
    output of a windowed block: `s = x + window_unpartition(r, window, pad_hw, (H, W))`.
    """
    _check(x, norm, r)
    expected = windows_shape(x, window) if window else x.shape
    if r.shape != expected:
        msg = f"add_layer_norm: residual shape {tuple(r.shape)}, expected {tuple(expected)}"
        raise ValueError(msg)
    s, y = torch.empty_like(x), torch.empty_like(x)
    _launch(x, r, norm, (s, y), (window, 1 if window else 0))
    return s, y


def layer_norm_windows(x: torch.Tensor, norm: Norm, window: int) -> torch.Tensor:
    """`window_partition(layer_norm(x), window)`: `[B * windows, window, window, C]` with zero padding tokens."""
    _check(x, norm)
    h, w = x.shape[1:3]
    alloc = torch.zeros if h % window or w % window else torch.empty
    y = alloc(windows_shape(x, window), device=x.device, dtype=x.dtype)
    _launch(x, None, norm, (None, y), (window, 2))
    return y
