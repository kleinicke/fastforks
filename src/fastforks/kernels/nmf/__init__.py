"""The non-negative matrix factorisation of Light-Ham-Net's decoder (`nmf.cu`), as `shared.mscan.nmf` computes it."""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import compute_capability, cubin_library

RANK = 64
SIGNATURES = {"coefficients": "p" * 7 + "ii", "products": "pppiii", "update_bases": "p" * 7 + "iii"}
SIGNATURES |= {f"step_{d}": "p" * 8 + "ii" for d in (256, 512, 1024)} | {"update_bases16": "p" * 7 + "iii"}
_AMD = {f"step_{d}_amd": SIGNATURES[f"step_{d}"] for d in (256, 512, 1024)}  # nmf.hip.cu: x in registers
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES | (_AMD if torch.version.hip else {}))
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


def fits16(x: torch.Tensor) -> bool:
    """Whether `factorise16` takes the channels of `x` `[B, C, H, W]`: a block of Turing has too little for 1024."""
    d = x.shape[1]
    return f"step_{d}" in SIGNATURES and (d < 1024 or compute_capability(x.device) >= (8, 0))  # noqa: PLR2004


def factorise16(x: torch.Tensor, bases: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank-16 factors of `x` (>= 0, float16 `[N, D]`, D 256, 512 or 1024) from the start `bases` `[D, 16]` (float32).

    Returns:
        `c` `[N, 16]` (float16) and `b` `[D, 16]` (float32), `c @ b.T` near `x`: the updates of `factorise`.
    """
    (n, d), dev = x.shape, x.device
    x = x.contiguous()
    if (
        x.dtype != torch.float16
        or bases.shape != (d, 16)
        or f"step_{d}" not in SIGNATURES
        or not n
        or x.data_ptr() % 16
    ):
        msg = f"nmf: x must be float16 [N, 256 | 512 | 1024], bases [D, 16], got {tuple(x.shape)}, {tuple(bases.shape)}"
        raise ValueError(msg)
    rows = -(-n // (32 * 16)) * 16
    parts, tiles, block = -(-n // rows), d // 64, (256, 1, 1)
    b = bases.float().contiguous().clone()
    b16, c16 = b.half(), torch.empty((n, 16), dtype=torch.float16, device=dev)
    c, sums = torch.empty((n, 16), device=dev), torch.empty((parts, d + 16, 16), device=dev)
    split = b.view(tiles, 64, 16)
    gram, scale, gain = split.transpose(1, 2) @ split, torch.ones(16, device=dev), None
    k, amd = load(dev), bool(torch.version.hip)
    step, smem = (f"step_{d}_amd", 0) if amd else (f"step_{d}", 64 * d + 12800)
    for i in range(steps + 1):
        out = sums if i < steps else None
        k.launch(step, (parts, 1, 1), block, x, b16, gram, scale, gain, c, out, c16, n, rows, smem=smem)
        if out is not None:
            new, gain = torch.empty(2, 16, device=dev)
            k.launch("update_bases16", (tiles, 1, 1), block, out, scale, b, b16, gram, new, gain, n, d, parts)
            scale = new
    return c16, b
