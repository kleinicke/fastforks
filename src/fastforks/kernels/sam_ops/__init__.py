"""SAM relative-position attention around SDPA: window partition + augmented operands in one pass, and back.

`pack` turns the qkv rows of the unpadded token grid into the `augmented` SDPA operands of `shared.sam_attention`
(the window partition included: padded tokens take the qkv bias, the qkv of upstream's zero padding); `unpack` turns
the SDPA output back into rows in image order. Replaces the partition / pad / einsum / copy chain (~25 launches per
block) with two. Used for windowed blocks only: in global blocks (64 + 64 relative columns) the kernel's CUDA-core
relative dot products are slower than PyTorch's tensor-core einsum.
"""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {
    "sam_pack": "pppppppiiiiiiiif",
    "sam_unpack": "ppllliiiiiil",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
MAX_SMEM = 48 * 1024  # bytes: q row, relative dot products and Rh / Rw rows of one token (static launch limit)


def pack(  # noqa: PLR0913, PLR0917 - the operands
    qkv: torch.Tensor,
    bias: torch.Tensor,
    heads: int,
    rh: torch.Tensor,
    rw: torch.Tensor,
    grid: tuple[int, int],
    window: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """The qkv rows `[gh * gw, 3C]` (fp16) -> `q', k', v'` `[windows, heads, wh * ww, dp]` and d; None if not supported.

    `bias` `[3C]` the qkv bias, `rh` `[wh, wh, d]` / `rw` `[ww, ww, d]` the relative-position tables (`get_rel_pos`).
    `scale = d ** -0.5` is folded into q', so SDPA runs with `scale=1`.
    """
    (gh, gw), (wh, ww) = grid, window
    c3 = qkv.shape[-1]
    d = c3 // 3 // heads
    tensors = (qkv, bias, rh, rw)
    if not (
        qkv.is_cuda
        and all(t.dtype == torch.float16 and t.device == qkv.device and t.is_contiguous() for t in tensors)
        and qkv.shape == (gh * gw, c3)
        and c3 == 3 * heads * d
        and d % 8 == 0  # 16-byte chunks
        and qkv.data_ptr() % 16 == 0
        and bias.data_ptr() % 16 == 0
        and 4 * (heads * d + (heads + d // 2 + 1) * (wh + ww)) <= MAX_SMEM
        and bias.shape == (c3,)
        and rh.shape == (wh, wh, d)
        and rw.shape == (ww, ww, d)
    ):
        return None
    n = d + wh + ww
    dp = n + -n % 8
    windows = -(-gh // wh) * -(-gw // ww)
    qa, ka, va = (qkv.new_empty((windows, heads, wh * ww, dp)) for _ in range(3))
    lib = load(qkv.device)
    grid3 = (windows * wh * ww, 1, 1)
    lib.launch(
        "sam_pack",
        grid3,
        (128, 1, 1),
        qkv,
        bias,
        rh,
        rw,
        qa,
        ka,
        va,
        gh,
        gw,
        wh,
        ww,
        -(-gw // ww),
        heads,
        d,
        dp,
        d**-0.5,
        smem=4 * (heads * d + (heads + d // 2 + 1) * (wh + ww)),
    )
    return qa, ka, va, d


def unpack(att: torch.Tensor, d: int, grid: tuple[int, int], window: tuple[int, int]) -> torch.Tensor | None:
    """SDPA output `[windows, heads, n, >= d]` -> image-order rows `[gh * gw, heads * d]`; None if unsupported."""
    (gh, gw), (wh, ww) = grid, window
    windows, heads, n = att.shape[:3]
    sb, sh, sn, sd = att.stride()
    if not (
        att.is_cuda
        and att.dtype == torch.float16
        and n == wh * ww
        and windows == -(-gh // wh) * -(-gw // ww)
        and att.shape[3] >= d
        and d % 2 == 0
        and sd == 1
        and sb % 2 == 0
        and sh % 2 == 0
        and sn % 2 == 0
        and att.data_ptr() % 4 == 0
    ):
        return None
    out = att.new_empty((gh * gw, heads * d))
    total = out.numel() // 2
    if total:
        load(att.device).launch(
            "sam_unpack",
            ((total + 255) // 256, 1, 1),
            (256, 1, 1),
            att,
            out,
            sb,
            sh,
            sn,
            gw,
            wh,
            ww,
            -(-gw // ww),
            heads,
            d,
            total,
        )
    return out
