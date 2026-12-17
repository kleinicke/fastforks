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


@pytest.mark.parametrize(("b", "n", "heads"), [(2, 37, 16), (1, 5, 4)])
def test_norm_apply_matches_group_norm_then_apply(b: int, n: int, heads: int) -> None:
    """The fused group_norm: within one fp16 rounding of `F.group_norm` + `apply` (fp32 statistics, other order)."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(n)

    def rnd(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", generator=g).half()

    qk = (rnd(b, n, 2, heads, 64).float() * 3 + 1).half()  # an offset and a scale: the statistics matter
    w, bb, cos, sin = rnd(2, 1, 64), rnd(2, 1, 64), rnd(b, n, 1, 1, 64), rnd(b, n, 1, 1, 64)
    try:
        out = rope_affine.norm_apply(qk, w, bb, (cos, sin), 1e-6)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    nrm = torch.nn.functional.group_norm(qk.view(b * n, 2 * heads, 64), 2 * heads, None, None, 1e-6)
    ref = rope_affine.apply(nrm.view_as(qk).contiguous(), w, bb, cos, sin)
    assert out is not None
    assert ref is not None
    torch.testing.assert_close(out.float(), ref.float(), atol=0.05, rtol=0.01)
    assert (out != ref).float().mean().item() < 0.02  # rare one-ulp differences only


@pytest.mark.parametrize(("n", "heads"), [(37, 16), (5, 4)])
def test_norm_apply_half_swap_matches_torch_chain(n: int, heads: int) -> None:
    """`half_swap` (LingBot-Map global blocks): group_norm, addcmul affine, `roll(32)` RoPE, up to group_norm ulps."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(n + 1)

    def rnd(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", generator=g).half()

    qk = (rnd(1, n, 2, heads, 64).float() * 3 + 1).half()
    w, bb, cos, sin = rnd(2, 1, 64), rnd(2, 1, 64), rnd(1, n, 1, 1, 64), rnd(1, n, 1, 1, 64)
    try:
        out = rope_affine.norm_apply(qk, w, bb, (cos, sin), 1e-6, half_swap=True)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    nrm = torch.nn.functional.group_norm(qk.view(n, 2 * heads, 64), 2 * heads, None, None, 1e-6).view_as(qk)
    y = torch.addcmul(bb, nrm, w)
    ref = torch.addcmul(y * cos, y.roll(32, -1), sin)
    assert out is not None
    torch.testing.assert_close(out.float(), ref.float(), atol=0.05, rtol=0.01)
    assert (out != ref).float().mean().item() < 0.02  # rare one-ulp differences only


@pytest.mark.parametrize("batch", [1, 3])
def test_rotate_after_layer_norm(batch: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    rng = torch.Generator(device="cuda").manual_seed(batch)
    q, k = torch.randn(batch, 37, 2, 16, 64, generator=rng, device="cuda").half().unbind(2)
    cos, sin = torch.randn(2, 37, 1, 64, generator=rng, device="cuda").half().unbind(0)
    try:
        outputs = rope_affine.RotateQK(q.device)(q, k, cos, sin)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    for out, x in zip(outputs, (q, k), strict=True):
        assert torch.equal(out, torch.addcmul(x * cos, _swap(x), sin))
