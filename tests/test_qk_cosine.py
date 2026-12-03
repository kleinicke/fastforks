"""qk_cosine: the in-place q and k normalisation of Swin V2 cosine attention matches `F.normalize`."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import qk_cosine

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("d", [16, 32, 64])
@pytest.mark.parametrize("heads", [1, 6])
def test_matches_normalize(d: int, heads: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(d + heads)
    rows = 1001
    qkv = (torch.randn(rows, 3, heads, d, device="cuda", generator=g) * 3).half()
    cosine = (torch.rand(heads, device="cuda", generator=g) * 90 + 1).half()
    ref = qkv.clone().float()
    ref[:, 0] = F.normalize(ref[:, 0], dim=-1) * cosine.float().view(heads, 1)
    ref[:, 1] = F.normalize(ref[:, 1], dim=-1)
    try:
        qk_cosine.normalize(qkv, cosine, heads, d)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    assert (qkv.float() - ref).abs().max().item() < 0.1  # q reaches 91: half spacing 0.06 there; k within 1e-3
    assert (qkv[:, 1].float() - ref[:, 1]).abs().max().item() < 2e-3
