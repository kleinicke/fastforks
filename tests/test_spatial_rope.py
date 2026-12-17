"""SAM memory attention on repeated spatial grids and unrotated pointer keys."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks.promptable_segmentation.models.sam2.net.position_encoding import apply_rotary_enc
from fastforks.shared.spatial_rope import spatial_attention


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("heads", "frames", "pointers", "queries"), [(1, 1, 0, 3), (1, 7, 28, 3), (8, 3, 32, 1), (8, 7, 0, 3)]
)
def test_memory_rotation(  # noqa: PLR0913 - coverage matrix
    *, device: str, dtype: torch.dtype, heads: int, frames: int, pointers: int, queries: int
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    rng = torch.Generator(device).manual_seed(528)
    grid = 49
    width = 256 // heads
    keys = frames * grid + pointers

    def project(batch: int, tokens: int) -> torch.Tensor:
        return torch.randn(batch, tokens, 256, device=device, generator=rng).to(dtype)

    def split(t: torch.Tensor) -> torch.Tensor:
        return t.unflatten(-1, (heads, width)).transpose(1, 2)

    q, k, v = project(queries, grid), project(3, keys), project(3, keys)
    phase = torch.randn(grid, width // 2, device=device, generator=rng, dtype=torch.complex64)
    spatial = frames * grid
    a, b = apply_rotary_enc(split(q), split(k)[:, :, :spatial], phase, repeat_freqs_k=frames > 1)
    original = k.clone()
    rotated = torch.cat((b, split(k)[:, :, spatial:]), dim=2) if pointers else b
    if queries == 1:
        a = a.expand(3, -1, -1, -1).contiguous()
    ref = F.scaled_dot_product_attention(a, rotated, split(v)).transpose(1, 2).flatten(2)
    result = spatial_attention(q, k, v, phase, pointers)
    torch.testing.assert_close(k[:, spatial:], original[:, spatial:], atol=0, rtol=0)
    torch.testing.assert_close(split(k), rotated, atol=0, rtol=0)
    torch.testing.assert_close(split(q), a[:queries], atol=0, rtol=0)
    torch.testing.assert_close(result, ref, rtol=0, atol=0)
