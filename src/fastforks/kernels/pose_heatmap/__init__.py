"""Pose heatmap kernels: the UDP crop gather (bit-identical to the portable loop), the heatmap maximum + DARK points."""

from pathlib import Path
from typing import Any

import torch

from fastforks._core.kernels import CubinModule, cubin_library, linear

SIGNATURES = {
    "udp_gather": "pppppppiiiiiil",
    "heat_decode_h": "plllliiippppp",
    "heat_decode_f": "plllliiippppp",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def udp_gather(  # noqa: PLR0913, PLR0917 - the kernel's arguments
    lib: CubinModule,
    pixels: torch.Tensor,
    x0: torch.Tensor,
    wx: torch.Tensor,
    y0: torch.Tensor,
    wy: torch.Tensor,
    sel: torch.Tensor,
    out: torch.Tensor,
    size: tuple[int, int],
) -> None:
    """Sum the `n` x `n` taps of rounded float32 `pixels` `[3, ih * iw]` into the crops `sel` of `out` `[P, 3, h, w]`.

    First columns `x0` `[S, w]` / rows `y0` `[S, h]` (int64), weights `wx` `[n, S, w]` / `wy` `[n, S, h]` (float32);
    the same float32 operations as the Sapiens2 pose `udp_crop` loop (bit-identical), rounded and clamped to 0..255.
    """
    n, s, w = wx.shape
    h = wy.shape[2]
    tensors = (pixels, x0, wx, y0, wy, sel, out)
    if not all(t.is_contiguous() for t in tensors) or out.shape[1:] != (3, h, w) or pixels.dtype != torch.float32:
        msg = "udp_gather: expects contiguous float32 pixels / weights / crops and int64 taps"
        raise ValueError(msg)
    grid, block = linear(s * h * w)
    lib.launch("udp_gather", grid, block, *tensors, n, size[0], size[1], h, w, s, s * h * w)


_DECODE_MAPS = 4  # maps per block (HM_MAPS)
DECODE_MAX_WIDTH = 1024  # one thread per heatmap column


def heatmap_decode(
    lib: CubinModule, hm: torch.Tensor, gauss: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(maximum, its first flat index int32, blurred maximum `[P, K]`, blurred values `[P, K, 7]`) of heatmaps.

    `hm` `[P, K, h, w]` fp16 or float32 with any strides; the blur is the separable 11-tap float32 `gauss` (rows, then
    columns, zero border); the 7 values are at DARK's points (dx, dy) = (0, 0), (1, 0), (-1, 0), (0, 1), (0, -1),
    (1, 1), (-1, -1) around the maximum, edge-clamped.
    """
    p, k, h, w = hm.shape
    if hm.dtype not in {torch.float16, torch.float32} or w > DECODE_MAX_WIDTH or gauss.numel() != 11:  # noqa: PLR2004
        msg = f"heatmap_decode: expects fp16 / float32 maps at most {DECODE_MAX_WIDTH} wide and 11 taps"
        raise ValueError(msg)
    f32: dict[str, Any] = {"dtype": torch.float32, "device": hm.device}
    score, peak, near = torch.empty(p, k, **f32), torch.empty(p, k, **f32), torch.empty(p, k, 7, **f32)
    index = torch.empty(p, k, dtype=torch.int32, device=hm.device)
    threads = -(-w // 32) * 32
    smem = _DECODE_MAPS * (w + 10) * 4
    name = "heat_decode_h" if hm.dtype == torch.float16 else "heat_decode_f"
    grid = (-(-k // _DECODE_MAPS), p, 1)
    lib.launch(name, grid, (threads, 1, 1), hm, *hm.stride(), k, h, w, gauss, score, index, peak, near, smem=smem)
    return score, index, peak, near
