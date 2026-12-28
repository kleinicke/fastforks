"""Scores of channel ("transposed") attention: DAT, Restormer, DaViT.

The norms of q and k and their products per head in one read of the tokens, instead of two norms, two normalised copies
and a product.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

DIMS = (16, 32, 48, 64, 96)  # the compiled head widths; others run on the next one
SIGNATURES = {**{f"gram{d}": "ppll" + "iiii" for d in DIMS}, "scores": "ppiii", "products": "ppiiif"}
_AMD = {f"gram{d}_amd": SIGNATURES[f"gram{d}"] for d in DIMS}  # channel_attn.hip.cu: a partial sum per wave
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES | (_AMD if torch.version.hip else {}))
_SHARE = 512  # tokens: at least so many per partial sum
_SHARES = 128  # partial sums of a map
_BLOCKS = 512  # partial sums of a call
_BLOCK = 128
_GROUP = 64  # channels a head of a 128-thread block
_AMD_MORE = 3  # times as many partial sums there
_TILE = 16  # channels that `gram{d}_amd` reads at a time


def fits(tokens: torch.Tensor, heads: int) -> bool:
    """Whether `scores` takes these tokens: packed fp16 `[B, N, 3 heads d]`, d even and at most 96."""
    d = tokens.shape[-1] // (3 * heads)
    aligned = tokens.stride(-1) == 1 and not (tokens.stride(0) | tokens.stride(1) | d) % 2 and not tokens.data_ptr() % 4
    return tokens.is_cuda and tokens.dtype is torch.float16 and aligned and 0 < d <= DIMS[-1] and tokens.numel() > 0


def scores(tokens: torch.Tensor, heads: int, *, scale: float | None = None) -> torch.Tensor:
    """float32 `[B, heads, d, d]`: `normalize(q) normalize(k)^T` over the N tokens `[q | k | v]` `[B, N, 3 heads d]`.

    With `scale`: `q k^T * scale`.
    """
    if not fits(tokens, heads):
        msg = f"Expected packed fp16 q, k, v tokens [B, N, 3 heads d] on CUDA, d even and <= {DIMS[-1]}"
        raise ValueError(msg)
    b, n, c = tokens.shape
    c //= 3
    d = c // heads
    amd = torch.version.hip is not None and c >= _TILE
    more = _AMD_MORE if amd else 1
    share = max(_SHARE // more, -(-n // min(more * _SHARES, max(1, more * _BLOCKS // (b * heads)))))
    share = -(-share // 64) * 64  # whole stages
    shares = -(-n // share)
    part = tokens.new_empty((b * heads, shares, d * d + 2 * d), dtype=torch.float32)
    out = tokens.new_empty((b, heads, d, d), dtype=torch.float32)
    k, dim = load(tokens.device), next(x for x in DIMS if x >= d)
    grid, block = (heads, shares, b), (128 if d <= _GROUP else 256, 1, 1)
    if amd:
        grid, block = (heads * (1 if d <= _GROUP else 2), shares, b), (32, 1, 1)
    k.launch(f"gram{dim}{'_amd' * amd}", grid, block, tokens, part, *tokens.stride()[:2], n, c, d, share)
    name, last = ("scores", ()) if scale is None else ("products", (scale,))
    k.launch(name, (-(-out.numel() // _BLOCK), 1, 1), (_BLOCK, 1, 1), part, out, b * heads, d, shares, *last)
    return out
