"""`torch_ln` (fp16 LayerNorm, one warp a row) gives the same bits as `F.layer_norm`."""

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import torch_ln


@pytest.mark.gpu
@pytest.mark.parametrize("c", [4, 36, 256, 300, 768, 1024, 1280, 3076, 4096])
def test_layer_norm_bit_equal(c: int) -> None:
    try:
        torch_ln.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("torch_ln binary not built")
    rng = torch.Generator(device="cuda").manual_seed(c)
    w = torch.randn(c, device="cuda", generator=rng).half()
    b = torch.randn(c, device="cuda", generator=rng).half()
    for scale, shift in ((1.0, 0.0), (300.0, -100.0)):
        x = (torch.randn(2, 67, c, device="cuda", generator=rng) * scale + shift).half()
        assert torch_ln.supported(x, w, b)
        assert torch.equal(torch_ln.norm(x, w, b, 1e-6), F.layer_norm(x, (c,), w, b, 1e-6))


@pytest.mark.gpu
def test_norm_falls_back() -> None:
    x = torch.randn(5, 12, device="cuda").half()
    w, b = torch.ones(12, device="cuda").half(), torch.zeros(12, device="cuda").half()
    cases = ((x.float(), w.float(), b.float()), (x[:, :8], w[:8], b[:8]), (x, None, None), (x[:, 2:], w[2:], b[2:]))
    for args in cases:
        assert not torch_ln.supported(*args)
        assert torch.equal(torch_ln.norm(*args, 1e-5), torch_ln.reference(*args, 1e-5))


def test_patch_takes_plain_last_dim_layer_norms() -> None:
    """`patch` (what `_build` runs for a card listing `torch_ln`) reroutes plain last-dim `nn.LayerNorm`s only."""

    class Sub(torch.nn.LayerNorm):
        pass

    net = torch.nn.Sequential(torch.nn.LayerNorm(8), torch.nn.Linear(8, 8), Sub(8), torch.nn.LayerNorm((2, 8)))
    other = torch.nn.LayerNorm(8)
    shared = torch.nn.LayerNorm(8)
    root = {"net": net, "more": [(other, shared)], "again": shared}
    x = torch.randn(3, 2, 8)
    want = [m(x) for m in (net, other)]
    assert torch_ln.patch(root) == 3  # net[0], other, shared once; not the subclass, not the 2-dim norm
    assert type(net[0]).forward is torch_ln._forward
    assert type(net[2]) is Sub
    assert type(net[3]) is torch.nn.LayerNorm
    assert all(torch.equal(m(x), w) for m, w in zip((net, other), want, strict=True))  # CPU: the reference path
