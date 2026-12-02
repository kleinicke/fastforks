"""Sapiens2 fp16 kernels.

The attention input (q / k RMSNorm, RoPE, repeated key / value heads) and the decoder's InstanceNorm + SiLU, with the
roundings of the portable path.
"""

from pathlib import Path

import torch

from fastforks._core.kernels import CubinModule, cubin_library, linear

SIGNATURES = {
    "qkv_prep": "ppppppppiiiifl",
    "inorm_stats": "ppiii",
    "inorm_finalize": "pppiiifi",
    "inorm_apply": "ppiil",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

HEAD_DIM = 64
_SPLITS = 64  # pixel slices of the InstanceNorm statistics
_ROWS = 8  # pixel rows per block of the statistics


def qkv_prep(  # noqa: PLR0913, PLR0917 - the kernel's arguments
    lib: CubinModule,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    heads: int,
    kv: int,
    extra: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalise and rotate the packed `[B, N, (heads + 2 kv) 64]` projection: q, k, v as `[B, heads, N, 64]` views."""
    b, n, width = qkv.shape
    if width != (heads + 2 * kv) * HEAD_DIM or heads % kv or not qkv.is_contiguous():
        msg = f"qkv_prep: {tuple(qkv.shape)} does not match {heads} heads and {kv} key / value heads of {HEAD_DIM}"
        raise ValueError(msg)
    q, k, v = (torch.empty(b, n, heads, HEAD_DIM, dtype=qkv.dtype, device=qkv.device) for _ in range(3))
    total = b * n * heads
    grid, block = linear(total * 32)
    lib.launch("qkv_prep", grid, block, qkv, q_weight, k_weight, sin, cos, q, k, v, n, heads, kv, extra, eps, total)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def inorm_silu_(lib: CubinModule, x: torch.Tensor, eps: float) -> torch.Tensor:
    """InstanceNorm (no affine) + SiLU of a channels-last fp16 `[B, C, H, W]` map, in place."""
    b, c, h, w = x.shape
    if c % 32 or not x.is_contiguous(memory_format=torch.channels_last):
        msg = "inorm_silu_: expects a channels-last fp16 map with a multiple of 32 channels"
        raise ValueError(msg)
    part = torch.empty(b, _SPLITS, c, 2, dtype=torch.float32, device=x.device)
    ab = torch.empty(b, c, 2, dtype=torch.float32, device=x.device)
    lib.launch("inorm_stats", (c // 32, b, _SPLITS), (32, _ROWS, 1), x, part, h * w, c, _SPLITS)
    grid, block = linear(b * c)
    lib.launch("inorm_finalize", grid, block, x, part, ab, h * w, c, _SPLITS, eps, b * c)
    grid, block = linear(x.numel() // 2)
    lib.launch("inorm_apply", grid, block, x, ab, h * w, c, x.numel() // 2)
    return x
