"""Fused convex upsampling of a two-channel optical flow field; FlowFormer's broad attention in one pass."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {"convex": "pppiiil", "broad_attn_h8i4d4": "ppppi"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def convex(flow: torch.Tensor, mask: torch.Tensor, upsample_factor: int = 8) -> torch.Tensor:
    """Softmax the nine neighbours and interpolate a batch of FP32 flow fields."""
    b, c, h, w = flow.shape
    k = upsample_factor
    if c != 2 or k not in (4, 8, 16) or mask.shape != (b, 9 * k * k, h, w) or flow.dtype != torch.float32:  # noqa: PLR2004 - two flow components
        msg = "Expected a two-channel FP32 flow field and its 4x, 8x or 16x convex mask"
        raise ValueError(msg)
    out = flow.new_empty((b, c, h * k, w * k))
    count = b * h * w * k * k
    load(flow.device).launch(
        "convex", *linear(count), flow.contiguous(), mask.float().contiguous(), out, h, w, k, count
    )
    return out


BROAD_MAX_J = 512  # flow.cu BA_MAX_J: the patches of a map held in shared memory


def broad_attention(qs: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
    """FlowFormer Small's broad attention `[N, 4, 32]` over each map's keys and values `k`, `v` (fp16 `[N, J, 32]`).

    `qs`: the scaled queries, fp32 `[32, 4]` (fp16 values), row `h 4 + i` token i's head-h query.

    None where the kernel does not apply (another geometry, a build without it).
    """
    n, j, c = k.shape
    if not (
        k.is_cuda
        and k.dtype == v.dtype == torch.float16
        and v.shape == k.shape
        and c == 32  # noqa: PLR2004 - 8 heads of 4 channels
        and 0 < j <= BROAD_MAX_J
        and k.is_contiguous()
        and v.is_contiguous()
        and qs.shape == (32, 4)
        and qs.dtype == torch.float32
        and qs.is_contiguous()
    ):
        return None
    library = load(k.device)
    if "broad_attn_h8i4d4" not in library.symbols:
        return None
    out = k.new_empty((n, 4, 32))
    library.launch("broad_attn_h8i4d4", (n, 1, 1), (256, 1, 1), k, v, qs, out, j)
    return out
