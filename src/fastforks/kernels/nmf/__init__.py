"""The non-negative matrix factorisation of Light-Ham-Net's decoder (`nmf.cu`), as `shared.mscan.nmf` computes it."""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

RANK = 64
SIGNATURES = {"coefficients": "p" * 7 + "ii", "products": "pppiii", "update_bases": "p" * 7 + "iii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_PARTS = 16  # fixed: of the rows, each summed up by a block


def factorise(x: torch.Tensor, bases: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank-64 factors of `x` (>= 0, float16 `[N, D]`, D a multiple of 64) from the start `bases` `[D, 64]` (float32).

    Returns:
        `c` `[N, 64]` and `b` `[64, D]` in float16, `c @ b` near `x`: softmax start coefficients, `steps` updates of the
        coefficients and the bases, one more of the coefficients.
    """
    (n, d), dev = x.shape, x.device
    x = x.contiguous()
    if x.dtype != torch.float16 or bases.shape != (d, RANK) or d % RANK or not n or not x.is_cuda or x.data_ptr() % 16:
        msg = f"nmf: x must be float16 [N, 64 i] on CUDA, bases [64 i, 64], got {tuple(x.shape)}, {tuple(bases.shape)}"
        raise ValueError(msg)
    rows = -(-n // (_PARTS * 32)) * 32
    tiles, parts, block = d // RANK, -(-n // rows), (128, 1, 1)
    b = bases.float().contiguous().clone()
    b16, c16 = b.T.half().contiguous(), torch.empty((n, RANK), dtype=torch.float16, device=dev)
    c, sums = torch.empty((n, RANK), device=dev), torch.empty((parts, tiles + 1, RANK, RANK), device=dev)
    split = b.view(tiles, RANK, RANK)
    gram, scale, gain = split.transpose(1, 2) @ split, torch.ones(RANK, device=dev), None
    k = load(dev)
    for i in range(steps + 1):
        k.launch("coefficients", (-(-n // 64), 1, 1), block, x, b16, gram, scale, gain, c, c16, n, d)
        if i < steps:
            k.launch("products", (tiles + 1, parts, 1), block, x, c16, sums, n, d, rows)
            new, gain = torch.empty(2, RANK, device=dev)
            k.launch("update_bases", (tiles, 1, 1), block, sums, scale, b, b16, gram, new, gain, n, d, parts)
            scale = new
    return c16, b16
