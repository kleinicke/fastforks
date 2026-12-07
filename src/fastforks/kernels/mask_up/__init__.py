"""mask_up: the activated image-size masks of MaskFormer-style heads, written straight into row strips (`mask_up.cu`).

`sigmoid_rows` forms fp16 `sigmoid(resize(resize(masks, mid)[..., :rh, :rw], size))` for a block of output rows,
with PyTorch's `upsample_bilinear2d` (align_corners=False) arithmetic and fp16 rounding after each step: bit-identical
to the torch ops (finite masks), without the intermediate grids or a separate sigmoid pass.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"mask_up128": "pp" + "i" * 15, "mask_up64": "pp" + "i" * 15, "sig_test": "ppi"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

_TY = 16
QPER = 32  # queries per block (8 / 16 / 32: 3.82 / 3.54 / 3.41 ms at 1080 x 1920)
_TAP = 16  # bytes of a Tap


def _plan(hm: int, mid: tuple[int, int], crop: tuple[int, int], size: tuple[int, int], tx: int) -> tuple[int, ...]:
    """Region bounds (rows, columns, x-pass rows) of one output tile and the shared memory they take."""
    r = math.ceil(_TY * crop[0] / size[0]) + 2
    c = math.ceil(tx * crop[1] / size[1]) + 2
    h = min(hm, math.ceil(r * hm / mid[0]) + 3)
    return r, c, h, 8 * h * c + (r + c) * _TAP + 8 * r * c


def _tile(
    masks: torch.Tensor, mid: tuple[int, int], crop: tuple[int, int], size: tuple[int, int]
) -> tuple[int, tuple[int, ...]] | None:
    """Tile width and plan: 128 columns, or 64 where that region exceeds 48 KB (and fits the device); None: too big."""
    hm = masks.shape[2]
    for tx in (128, 64):
        p = _plan(hm, mid, crop, size, tx)
        if p[3] <= 48 * 1024:
            return tx, p
    if p[3] <= torch.cuda.get_device_properties(masks.device).shared_memory_per_block_optin:
        return 64, p
    return None


def supported(masks: torch.Tensor, mid: tuple[int, int], crop: tuple[int, int], size: tuple[int, int]) -> bool:
    """Whether `sigmoid_rows` takes these contiguous fp16 CUDA masks `[1, Q, h, w]` and sizes."""
    return (
        masks.dtype == torch.float16
        and masks.is_cuda
        and masks.dim() == 4  # noqa: PLR2004
        and masks.shape[0] == 1
        and masks.is_contiguous()
        and masks.shape[1] * size[0] * size[1] < 2**31
        and _tile(masks, mid, crop, size) is not None
    )


def sigmoid_rows(  # noqa: PLR0913, PLR0917 - the three sizes, the row block
    masks: torch.Tensor,
    mid: tuple[int, int],
    crop: tuple[int, int],
    size: tuple[int, int],
    row0: int,
    out: torch.Tensor,
) -> None:
    """Write rows `row0 ..` of `sigmoid(resize(resize(masks, mid)[..., :crop], size))` into `out` `[1, Q, rows, W]`."""
    q, hm, wm = masks.shape[1:]
    rows = out.shape[2]
    if not supported(masks, mid, crop, size) or out.shape != (1, q, rows, size[1]) or not out.is_contiguous():
        msg = "mask_up: needs contiguous fp16 CUDA masks [1, Q, h, w] and out [1, Q, rows, W]"
        raise ValueError(msg)
    tx, (r, c, h, smem) = _tile(masks, mid, crop, size)
    load(masks.device).launch(
        f"mask_up{tx}", (-(-size[1] // tx), -(-rows // _TY), -(-q // QPER)), (tx // 8 * _TY, 1, 1),
        masks, out, q, hm, wm, *mid, *crop, *size, row0, rows, QPER, r, c, h, smem=smem,
    )  # fmt: skip
