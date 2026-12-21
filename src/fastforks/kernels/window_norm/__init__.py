"""Fused residual add + row LayerNorm through the window layout of Swin / Hiera / ViTDet blocks.

`add_layer_norm` un-partitions a windowed attention output, adds the residual and normalises in one pass;
`layer_norm_windows` normalises straight into the zero-padded windows (`window_partition(layer_norm(x))`). `shift`:
the windows of the padded map rolled by (-shift, -shift), as Swin's shifted blocks (builds with `shifts`); `layer_norm`
is the plain row LayerNorm. fp16 maps, fp32 statistics and affine parameters; bit-equal to the separate fp16 add,
layout copies and `sr_norm.layer_norm`.
"""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {
    **{f"window_norm{width}_v{vectors}": "pppppplifiiiii" for width in (4, 8) for vectors in (1, 2, 4, 8)},
    **{f"window_norm{width}s_v{vectors}": "pppppplifiiiiii" for width in (4, 8) for vectors in (1, 2, 4, 8)},
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

Norm = tuple[torch.Tensor, torch.Tensor, float]  # fp32 weight, fp32 bias, eps


def supported(channels: int) -> bool:
    """Whether four or eight half values per thread cover the channel width (as `sr_norm.supported`)."""
    return channels > 0 and channels % 4 == 0 and channels <= (2048 if channels % 8 == 0 else 1024)


def shifts(device: torch.device) -> bool:
    """Whether the build on `device` has the shifted-window kernels (`shift` > 0; older builds do not).

    Their `layer_norm_windows` also writes the padding tokens' zeros itself (older builds zero-fill the output first).
    """
    return "window_norm8s_v1" in load(device).symbols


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


def _launch(x: torch.Tensor, r: torch.Tensor | None, norm: Norm, outs: tuple, window: tuple[int, int, int]) -> None:
    """`outs`: the sum (or None) and the normed map; `window`: size, flags, shift.

    Flags: bit 0 `r`, bit 1 `y` window-ordered; bit 2 (shifted-window builds) the rows are `y`'s window rows.
    """
    size, flags, shift = window
    if shift and not 0 < shift < size:
        msg = f"window_norm: shift {shift} needs 0 < shift < window ({size})"
        raise ValueError(msg)
    _, h, w, channels = x.shape
    width = 8 if channels % 8 == 0 else 4
    s, y = outs
    rows = (y if flags & 4 else x).numel() // channels
    if rows == 0:
        return
    group, vectors = _plan(channels, width)
    weight, bias, eps = norm
    grid = ((rows * group + 255) // 256, 1, 1)
    args = (x, 0 if r is None else r, weight, bias, 0 if s is None else s, y, rows, channels, eps, group)
    lib = load(x.device)
    if not (shift or flags & 4):
        lib.launch(f"window_norm{width}_v{vectors}", grid, (256, 1, 1), *args, h, w, size, flags)
    elif shifts(x.device):
        lib.launch(f"window_norm{width}s_v{vectors}", grid, (256, 1, 1), *args, h, w, size, flags, shift)
    else:
        msg = "window_norm: this build has no shifted-window kernels (`shifts`)"
        raise ValueError(msg)


def add_layer_norm(
    x: torch.Tensor, r: torch.Tensor, norm: Norm, *, window: int = 0, shift: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """`s = x + r` (fp16) and `layer_norm(s)` in one pass; both `[B, H, W, C]` like `x`.

    `window` > 0: `r` is window-ordered, `[B * windows, window, window, C]` of the zero-padded map, as the attention
    output of a windowed block: `s = x + window_unpartition(r, window, pad_hw, (H, W))`. `shift` > 0: of the map rolled
    by (-shift, -shift), so `s = x + roll(window_unpartition(r), (shift, shift))` cropped to `[H, W]`.
    """
    _check(x, norm, r)
    expected = windows_shape(x, window) if window else x.shape
    if r.shape != expected:
        msg = f"add_layer_norm: residual shape {tuple(r.shape)}, expected {tuple(expected)}"
        raise ValueError(msg)
    s, y = torch.empty_like(x), torch.empty_like(x)
    _launch(x, r, norm, (s, y), (window, 1 if window else 0, shift))
    return s, y


def layer_norm_windows(x: torch.Tensor, norm: Norm, window: int, *, shift: int = 0) -> torch.Tensor:
    """`window_partition(layer_norm(x), window)`: `[B * windows, window, window, C]` with zero padding tokens.

    `shift` > 0: the windows of the padded map rolled by (-shift, -shift), as Swin's shifted blocks.
    """
    _check(x, norm)
    h, w = x.shape[1:3]
    rows = shifts(x.device)  # one thread group per window row, padding rows written as zeros
    alloc = torch.zeros if (h % window or w % window) and not rows else torch.empty
    y = alloc(windows_shape(x, window), device=x.device, dtype=x.dtype)
    _launch(x, None, norm, (None, y), (window, 6 if rows else 2, shift))
    return y


def layer_norm(x: torch.Tensor, norm: Norm) -> torch.Tensor:
    """The row LayerNorm of contiguous fp16 CUDA tokens `[..., C]` (as `sr_norm.layer_norm`), same shape."""
    x4 = x.view(1, 1, -1, x.shape[-1]) if x.ndim else x
    _check(x4, norm)
    y = torch.empty_like(x)
    _launch(x4, None, norm, (None, y.view(x4.shape)), (0, 0, 0))
    return y
