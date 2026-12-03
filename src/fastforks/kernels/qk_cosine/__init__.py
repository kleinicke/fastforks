"""In-place L2 normalisation of the q and k rows of a packed qkv tensor (Swin V2 cosine attention)."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"qk_cosine": "pplii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
HEAD_DIMS = (16, 32, 64)


def supported(qkv: torch.Tensor, cosine: torch.Tensor, heads: int, d: int) -> bool:
    """Whether `normalize` applies: contiguous aligned CUDA fp16 `[..., 3 * heads * d]`, d in 16 / 32 / 64."""
    return (
        qkv.is_cuda
        and qkv.dtype == torch.float16
        and qkv.is_contiguous()
        and qkv.shape[-1] == 3 * heads * d
        and d in HEAD_DIMS
        and cosine.numel() == heads
        and cosine.dtype == torch.float16
        and cosine.is_contiguous()
        and qkv.data_ptr() % 16 == 0
    )


def normalize(qkv: torch.Tensor, cosine: torch.Tensor, heads: int, d: int) -> None:
    """Normalise q (times `cosine`) and k of the packed `qkv` `[..., 3, heads, d]` in place (fp16, per head)."""
    groups = qkv.numel() // (3 * heads * d) * 2 * heads
    tpr = d // 8
    threads = 256
    load(qkv.device).launch(
        "qk_cosine", ((groups * tpr + threads - 1) // threads, 1, 1), (threads, 1, 1), qkv, cosine, groups, heads, tpr
    )
