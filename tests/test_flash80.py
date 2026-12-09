"""flash80: head dim 80 / 72 flash attention agrees with SDPA (ragged lengths, strided qkv views, every precision)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import flash80

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("d", [80, 72])
@pytest.mark.parametrize("n", [1000, 77, 2049])
@pytest.mark.parametrize("variant", ["hh", "fh", "ff"])
@pytest.mark.parametrize("batch", [1, 2])
def test_matches_sdpa(d: int, n: int, variant: str, batch: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(d + n)
    h = 16 if n > 1000 else 3
    qkv = torch.randn(batch, n, 3, h, d, device="cuda", generator=g).half()  # views of one packed qkv, as the ViT has
    q, k, v = qkv.unbind(2)
    try:
        o = flash80.Flash80._run(variant, q, k, v, d**-0.5)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    ref = F.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v))).transpose(1, 2)
    assert o.shape == ref.shape
    assert (o.float() - ref.float()).abs().max().item() < 5e-3


def test_overflow_falls_back_to_a_wider_variant() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    q = torch.randn(1, 300, 2, 80, device="cuda").half() * 40  # q k^T far past the fp16 range
    fl = flash80.Flash80("hh")
    try:
        o = fl(q, q, q, 80**-0.5)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    assert torch.isfinite(o).all()
