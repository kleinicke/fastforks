"""rope_affine: the fused rotary embedding of normalised q / k is bit-identical to the four-op PyTorch chain."""

from __future__ import annotations

import pytest
import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import rope_affine

pytestmark = pytest.mark.gpu


def _swap(t: torch.Tensor) -> torch.Tensor:
    return t.index_select(-1, torch.arange(64, device=t.device) ^ 16)


@pytest.mark.parametrize(("b", "n", "heads"), [(2, 37, 16), (1, 5, 4)])
def test_matches_addcmul_chain(b: int, n: int, heads: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(n)

    def rnd(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", generator=g).half()

    nrm, w, bb = rnd(b, n, 2, heads, 64), rnd(2, 1, 64), rnd(2, 1, 64)
    cos, sin = rnd(b, n, 1, 1, 64), rnd(b, n, 1, 1, 64)
    try:
        out = rope_affine.apply(nrm, w, bb, cos, sin)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    ref = torch.addcmul(torch.addcmul(bb * cos, _swap(bb), sin), nrm, w * cos).addcmul_(_swap(nrm), _swap(w) * sin)
    assert out is not None
    assert torch.equal(out, ref)
