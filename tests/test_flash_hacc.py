"""flash_hacc: fp16-accumulate flash attention agrees with SDPA (head dims 64 and zero-padded 40, ragged lengths)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import flash_hacc

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("d", [64, 40])
@pytest.mark.parametrize(("nq", "nk"), [(1000, 1000), (333, 77)])
@pytest.mark.parametrize("tiles", [1, 2])
def test_matches_sdpa(d: int, nq: int, nk: int, tiles: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(d + nq)
    h = 3
    qkv = [torch.randn(1, n, h, d, device="cuda", generator=g).half().transpose(1, 2) for n in (nq, nk, nk)]
    try:
        o = flash_hacc.attention(*qkv, tiles=tiles)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    ref = F.scaled_dot_product_attention(*qkv)
    assert o.shape == ref.shape
    assert (o.float() - ref.float()).abs().max().item() < 5e-3
