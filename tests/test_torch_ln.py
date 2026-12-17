"""`torch_ln` (fp16 LayerNorm, one warp a row) gives the same bits as `F.layer_norm`."""

from unittest.mock import Mock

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
        assert torch.equal(torch_ln.layer_norm(x, w, b, 1e-6), F.layer_norm(x, (c,), w, b, 1e-6))


@pytest.mark.gpu
def test_short_eager_norm_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    x = torch.randn(513, 768, device="cuda", dtype=torch.float16)
    w, b = torch.ones_like(x[0]), torch.zeros_like(x[0])
    kernel = Mock(return_value=x)
    monkeypatch.setattr(torch_ln, "layer_norm", kernel)
    monkeypatch.setattr(torch_ln, "_eager_limit", lambda _device: 384 * 1024)

    short = x[:-1]
    assert torch.equal(torch_ln.norm(short, w, b, 1e-6), torch_ln.reference(short, w, b, 1e-6))
    kernel.assert_not_called()
    torch_ln.norm(x, w, b, 1e-6)
    kernel.assert_called_once_with(x, w, b, 1e-6)
    kernel.reset_mock()
    with torch.autocast("cuda"):
        torch_ln.norm(short, w, b, 1e-6)
    kernel.assert_called_once_with(short, w, b, 1e-6)
    kernel.reset_mock()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    torch_ln.norm(short, w, b, 1e-6)
    kernel.assert_called_once_with(short, w, b, 1e-6)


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


@pytest.mark.gpu
def test_dense_grid_dispatch_reads_each_layers_affine(monkeypatch: pytest.MonkeyPatch) -> None:
    layers = torch.nn.ModuleList([torch.nn.LayerNorm(64, eps=eps) for eps in (1e-5, 1e-3)]).cuda().half()
    x = torch.randn(2, 257, 64, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        layers[1].bias.fill_(0.25)
    assert torch_ln.dense_grid_forward(layers[0], x) is torch.nn.LayerNorm.forward
    assert torch_ln.patch(layers) == 2
    monkeypatch.setattr(torch_ln, "_eager_limit", lambda _device: x.numel())
    eager = torch_ln.dense_grid_forward(layers[0], x)
    assert eager is torch_ln._dense_native
    try:
        torch_ln.load(x.device)
    except KernelUnavailableError:
        pytest.skip("torch_ln binary not built")
    monkeypatch.setattr(torch_ln, "_eager_limit", lambda _device: 0)
    kernel = torch_ln.dense_grid_forward(layers[0], x)
    assert kernel is torch_ln._dense_kernel
    for layer in layers:
        want = torch_ln.reference(x, layer.weight, layer.bias, layer.eps)
        assert torch.equal(eager(layer, x), want)
        assert torch.equal(kernel(layer, x), want)
    assert torch_ln.dense_grid_forward(layers[0], x[:, :-1]) is torch_ln._forward
