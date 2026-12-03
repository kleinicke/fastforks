"""flash80: flash attention forward for head dims 80 and 72 (`flash80_*`), fp16 in / out, optional fp16 accumulation."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library
from fastforks.kernels.fastbb import Flash64

_FLASH = "pppp" + "ii" + "lii" * 4 + "f"  # q k v o, N, H, then (batch, token, head) strides of q k v o, scale * log2 e
HEAD_DIMS = (72, 80)
SIGNATURES = {f"flash{d}_r{r}_{v}": _FLASH for d in HEAD_DIMS for r in (1, 2) for v in ("hh", "fh", "ff")}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_LOG2E = math.log2(math.e)
_SMALL = 36 * 2 * 128 * 4  # fewer (tokens x batch x heads) than this: 64-row CTAs fill the GPU better


class Flash80(Flash64):
    """`softmax(q k^T * scale) v` for fp16 CUDA `[B, N, heads, d]` views, d = 72 or 80 (`Flash64`'s fallback)."""

    @staticmethod
    def _run(variant: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        b, n, h, d = q.shape
        if d not in HEAD_DIMS:
            msg = f"flash80: head dim {d} (expected one of {HEAD_DIMS})"
            raise ValueError(msg)
        for name, t in (("q", q), ("k", k), ("v", v)):
            if t.dtype != torch.float16 or not t.is_cuda or t.shape != q.shape or t.stride(-1) != 1:
                msg = f"flash80: {name} must be a float16 CUDA {tuple(q.shape)} tensor with unit last stride"
                raise ValueError(msg)
        o = torch.empty((b, n, h, d), device=q.device, dtype=q.dtype)
        rm = 2 if n * b * h >= _SMALL else 1
        br = 64 * rm
        load(q.device).launch(
            f"flash{d}_r{rm}_{variant}", ((n + br - 1) // br, b * h, 1), (128, 1, 1), q, k, v, o, n, h,
            q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
            float(scale * _LOG2E),
        )  # fmt: skip
        return o
