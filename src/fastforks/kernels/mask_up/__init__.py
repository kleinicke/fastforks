"""mask_up: the activated image-size masks of MaskFormer-style heads, written straight into row strips (`mask_up.cu`).

`sigmoid_rows` forms fp16 `sigmoid(resize(resize(masks, mid)[..., :rh, :rw], size))` for a block of output rows,
with PyTorch's `upsample_bilinear2d` (align_corners=False) arithmetic and fp16 rounding after each step: bit-identical
to the torch ops (finite masks), without the intermediate grids or a separate sigmoid pass.

`classify` goes on to the semantic scores `einsum("bqc,bqhw->bchw", probs, masks)` (tensor cores, fp32 accumulation)
or their argmax, per output tile, without the activated masks or the scores in memory.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import torch

from fastforks._core.kernels import cubin_library, shared_memory

_MT = (2, 4, 6, 8, 10)  # `mask_cls` instances: 16-class tiles
SIGNATURES = {
    "mask_up128": "pp" + "i" * 15,
    "mask_up64": "pp" + "i" * 15,
    "sig_test": "ppi",
    **{f"mask_cls{mt}": "ppp" + "i" * 15 for mt in _MT},
}
_AMD = {f"mask_cls{mt}_amd": SIGNATURES[f"mask_cls{mt}"] for mt in _MT}  # mask_up.hip.cu
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES | (_AMD if torch.version.hip else {}))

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
    if p[3] <= shared_memory(masks.device):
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
    tx, (r, c, h, smem) = cast("tuple[int, tuple[int, ...]]", _tile(masks, mid, crop, size))  # supported(): not None
    load(masks.device).launch(
        f"mask_up{tx}", (-(-size[1] // tx), -(-rows // _TY), -(-q // QPER)), (tx // 8 * _TY, 1, 1),
        masks, out, q, hm, wm, *mid, *crop, *size, row0, rows, QPER, r, c, h, smem=smem,
    )  # fmt: skip


_CTY, _CTX, _KQ, _SST = 8, 16, 16, 24  # `mask_cls` tile rows / columns, queries per chunk, S row stride


def _cls_smem(
    masks: torch.Tensor, mid: tuple[int, int], crop: tuple[int, int], size: tuple[int, int]
) -> tuple[int, ...]:
    """`mask_cls` region bounds (rows, columns, x-pass rows, mask words per row) and its shared memory."""
    hm, wm = masks.shape[2:]
    r = math.ceil(_CTY * crop[0] / size[0]) + 2
    c = math.ceil(_CTX * crop[1] / size[1]) + 2
    h = min(hm, math.ceil(r * hm / mid[0]) + 3)
    w = min(wm // 2, (math.ceil(c * wm / mid[1]) + 3) // 2 + 1)
    activated = 0 if torch.version.hip else _CTY * _CTX * _SST * 2  # in registers on AMD GPUs
    return r, c, h, w, activated + _KQ * (h + r) * c * 4 + (r + h) * c * _TAP + (_KQ + 1) * h * w * 4


def classify_supported(
    masks: torch.Tensor, classes: int, mid: tuple[int, int], crop: tuple[int, int], size: tuple[int, int]
) -> bool:
    """Whether `classify` takes these masks (as `supported`) with up to 160 classes."""
    return (
        supported(masks, mid, crop, size)
        and 0 < classes <= 16 * _MT[-1]
        and size[0] < 2**19
        and masks.shape[3] % 2 == 0  # 4-byte mask words
        and masks.data_ptr() % 4 == 0
        and _cls_smem(masks, mid, crop, size)[4] <= shared_memory(masks.device)
    )


def classify(  # noqa: PLR0913, PLR0917 - the three sizes
    masks: torch.Tensor,
    probs: torch.Tensor,
    mid: tuple[int, int],
    crop: tuple[int, int],
    size: tuple[int, int],
    out: torch.Tensor,
) -> None:
    """Semantic scores of `probs` `[1, Q, C]` and the activated masks (as `sigmoid_rows`, all rows) into `out`.

    `out` is fp16 `[1, C, H, W]` (the scores, rounded from fp32 sums) or int64 `[H, W]` (their argmax).
    """
    q, c = probs.shape[1:]
    labels = out.dtype == torch.int64
    shape = size if labels else (1, c, *size)
    if (
        not classify_supported(masks, c, mid, crop, size)
        or probs.shape[:2] != (1, masks.shape[1])
        or probs.dtype != torch.float16
        or out.shape != shape
        or not out.is_contiguous()
        or out.dtype not in {torch.int64, torch.float16}
    ):
        msg = "mask_up.classify: needs mask_up masks, fp16 probs [1, Q, <= 160], out int64 [H, W] / fp16 [1, C, H, W]"
        raise ValueError(msg)
    mt = next(m for m in _MT if 16 * m >= c)
    kc = -(-q // _KQ) * _KQ // 16
    a = probs.new_zeros((16 * mt, kc * 16))
    a[:c, :q] = probs[0].T
    if amd := torch.version.hip is not None:  # [chunk][class][query]
        a = a.view(16 * mt, kc, 16).transpose(0, 1).contiguous()
    else:  # fragment order [chunk][class tile][lane = row * 4 + column pair][register = k half * 2 + row half][pair]
        a = a.view(mt, 2, 8, kc, 2, 4, 2).permute(3, 0, 2, 5, 4, 1, 6).contiguous()
    r, cc, h, nw, smem = _cls_smem(masks, mid, crop, size)
    load(masks.device).launch(
        f"mask_cls{mt}{'_amd' * amd}", (-(-size[1] // _CTX), -(-size[0] // _CTY), 1), (_CTY * 32, 1, 1),
        masks, a, out, q, c, *masks.shape[2:], *mid, *crop, *size, r, cc, h, nw, int(not labels), smem=smem,
    )  # fmt: skip
