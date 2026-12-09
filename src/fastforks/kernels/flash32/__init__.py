"""flash32: flash attention forward for head dim 32 (`flash32_*`), fp16 in / out, optional fp16 accumulation."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library
from fastforks.kernels.fastbb import FLASH_VARIANTS, Flash64

_FLASH = "pppp" + "ii" + "lii" * 4 + "f"  # q k v o, N, H, then (batch, token, head) strides of q k v o, scale * log2 e
SIGNATURES = {f"flash32_{v}": _FLASH for v in FLASH_VARIANTS}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_LOG2E = math.log2(math.e)


class Flash32(Flash64):
    """`softmax(q k^T * scale) v` for fp16 CUDA `[B, N, heads, 32]` views (`Flash64`'s overflow fallback)."""

    @staticmethod
    def _run(variant: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        b, n, h, d = q.shape
        for name, t in (("q", q), ("k", k), ("v", v)):
            if d != 32 or t.dtype != torch.float16 or not t.is_cuda or t.shape != q.shape or t.stride(-1) != 1:  # noqa: PLR2004
                msg = f"flash32: {name} must be a float16 CUDA [B, N, heads, 32] tensor with unit last stride"
                raise ValueError(msg)
        o = torch.empty((b, n, h, d), device=q.device, dtype=q.dtype)
        load(q.device).launch(
            f"flash32_{variant}", ((n + 63) // 64, b * h, 1), (128, 1, 1), q, k, v, o, n, h,
            q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
            float(scale * _LOG2E),
        )  # fmt: skip
        return o
