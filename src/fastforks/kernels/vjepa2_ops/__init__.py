"""V-JEPA 2 fp16 kernels: the interleaved 3D RoPE of q and k, in place on the packed qkv projection."""

from pathlib import Path

import torch

from fastforks._core.kernels import CubinModule, cubin_library, linear

SIGNATURES = {"rope_qk": "pppiil"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

HEAD_DIM = 64


def rope_qk_(lib: CubinModule, qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate q and k of the packed fp16 `[B, N, 3, heads, 64]` projection in place (fp16 `cos` / `sin` `[N, 64]`).

    Bit-identical to the portable `x * cos + stack(-x[..., 1::2], x[..., 0::2]).flatten(-2) * sin` in fp16.

    Raises:
        ValueError: Shapes, dtypes or a layout the kernel cannot read.
    """
    b, n, three, heads, d = qkv.shape
    ok = qkv.dtype == cos.dtype == sin.dtype == torch.float16 and all(t.is_contiguous() for t in (qkv, cos, sin))
    if not ok or three != 3 or d != HEAD_DIM or cos.shape != (n, d) or sin.shape != (n, d):  # noqa: PLR2004
        msg = f"rope_qk_: expects contiguous fp16 [B, N, 3, heads, {HEAD_DIM}] and [N, {HEAD_DIM}] tables, got"
        msg += f" {tuple(qkv.shape)} {qkv.dtype}, {tuple(cos.shape)} {cos.dtype}, {tuple(sin.shape)} {sin.dtype}"
        raise ValueError(msg)
    total = b * n * 2 * heads * (HEAD_DIM // 8)
    lib.launch("rope_qk", *linear(total), qkv, cos, sin, n, heads, total)
    return qkv
