"""Memory attention of the SAM 2 and SAM 3 video trackers: in-place spatial rotary embeddings and the attention."""

from pathlib import Path

import torch
import torch.nn.functional as F

from fastforks._core.kernels import cubin_library, linear
from fastforks.kernels import flash_hacc
from fastforks.kernels._gemm import newer_tensor_cores, torch_attention

SIGNATURES = {"rotate_pairs": "pppiiiil", "attend64": "pppplllii", "attend256": "pppplllii"}
_MEMORY = 64  # columns of the memory features
_AMD_ROWS = 1024  # queries from which our kernel is faster than PyTorch's on an AMD GPU
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def rotate_(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], spatial: int) -> torch.Tensor:
    """Rotate the first `spatial` projected tokens in each object, repeating the position table per memory frame."""
    b, tokens, d = x.shape
    cos, sin = rope
    if x.dtype != torch.float16 or not x.is_contiguous() or d % 2 or x.data_ptr() % 4:
        msg = "Expected contiguous aligned fp16 projection with even width"
        raise ValueError(msg)
    if any(
        y.shape != cos.shape
        or y.dtype != torch.float32
        or y.device != x.device
        or not y.is_contiguous()
        or y.data_ptr() % 8
        for y in rope
    ):
        msg = "Expected two aligned dense float32 rotation tables on the projection device"
        raise ValueError(msg)
    if (
        cos.ndim != 3  # noqa: PLR2004 - [1, spatial tokens, channels]
        or cos.shape != (1, cos.shape[1], d)
        or not 0 < spatial <= tokens
        or not cos.shape[1]
        or spatial % cos.shape[1]
    ):
        msg = "Expected one full rotation table per spatial frame and optional trailing object pointers"
        raise ValueError(msg)
    pairs = d // 2
    n = b * spatial * pairs
    load(x.device).launch("rotate_pairs", *linear(n), x, cos, sin, spatial, tokens, cos.shape[1], pairs, n)
    return x


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """`softmax(q k^T / 16) v` of fp16 `q` `[B or 1, Nq, 256]`, `k` `[B, Nk, 256]`, `v` `[B, Nk, 64 or 256]`.

    `q` and `k` contiguous, any batch and row strides of `v`. Scores accumulate in fp16 by 64 columns: for these
    networks' |q.k| < 500. PyTorch's kernel runs where it is faster (`flash_hacc`).
    """
    b, nk, d = k.shape
    nq, dv = q.shape[1], v.shape[2]
    if (
        not q.dtype == k.dtype == v.dtype == torch.float16
        or q.shape != (q.shape[0], nq, 256)
        or q.shape[0] not in {1, b}
        or d != 256  # noqa: PLR2004 - the compiled width
        or v.shape != (b, nk, dv)
        or dv not in {_MEMORY, 256}
        or not (q.is_contiguous() and k.is_contiguous())
        or v.stride(2) != 1
        or (q.data_ptr() | k.data_ptr() | v.data_ptr()) % 16
        or (v.stride(0) | v.stride(1)) % 8
        or not nq * nk * b
    ):
        msg = "Expected fp16 q, k [B, N, 256] (contiguous) and v [B, Nk, 64 or 256], 16-byte aligned rows"
        raise ValueError(msg)
    whole = q.expand(b, -1, -1)[:, None]
    if torch.version.hip:  # RX 7900 XTX, 5184 queries and 36352 keys: 3.1 ms, PyTorch 5.8; 256 columns: 11.3 and 6.0
        ours = dv == _MEMORY and b * nq >= _AMD_ROWS
    else:
        ours = not newer_tensor_cores(q.get_device()) and flash_hacc._worth(whole, nk, masked=False, every=True)  # noqa: SLF001
    if not ours:
        # its kernels take values as wide as the keys only
        out = torch_attention(whole.contiguous(), k[:, None], F.pad(v, (0, d - dv))[:, None])
        return out[:, 0, :, :dv]
    out = q.new_empty((b, nq, dv))
    grid = (-(-nq // 64), b, 1)
    qb = q.stride(0) if q.shape[0] > 1 else 0
    load(q.device).launch(f"attend{dv}", grid, (128, 1, 1), q, k, v, out, qb, v.stride(0), v.stride(1), nq, nk)
    return out
