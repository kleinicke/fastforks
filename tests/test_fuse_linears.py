"""Kernels mode runs every float16 linear layer of a network on the fused GEMM (`conv_ops.fuse_linears`)."""

from __future__ import annotations

import functools

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.patch import override, reachable
from fastforks._optimize import conv_ops
from fastforks.detection._attention import Attention
from fastforks.kernels import cudnn_hacc
from fastforks.shared.activations import linear_relu


class _Own(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) + 1


def _net() -> nn.ModuleDict:
    relu = nn.Linear(64, 48)
    override(relu, linear_relu)
    return nn.ModuleDict({"fits": nn.Linear(64, 48), "head": nn.Linear(64, 5), "own": _Own(64, 48), "relu": relu})


def test_fuse_linears_keeps_other_forwards_and_dtypes() -> None:
    """Modules with a forward of their own, float32, the CPU and gradients keep PyTorch's results."""
    net = _net()
    x = torch.randn(3, 7, 64, requires_grad=True)
    want = {k: m(x) for k, m in net.items()}
    conv_ops.fuse_linears({"nets": [net]})
    for k, m in net.items():
        assert torch.equal(m(x), want[k])
        assert isinstance(m, nn.Linear)
    want["fits"].sum().backward()
    assert x.grad is not None


def test_fuse_linears_reaches_products_with_other_weights() -> None:
    """A module that multiplies by slices of its own weight calls `self.linear`."""
    attention, x = Attention(64, 4), torch.randn(2, 9, 64)
    for p in attention.parameters():
        nn.init.normal_(p)
    want = attention(x, x, x)
    conv_ops.fuse_linears(attention)
    assert attention.linear is conv_ops.linear
    assert torch.equal(attention(x, x, x), want)


def test_reachable_walks_containers_once() -> None:
    a, b = nn.Linear(8, 8), nn.Sequential(nn.Linear(8, 8))
    found = list(reachable({"a": [a, (b, a)], "tensor": torch.zeros(1), "type": nn.Linear}))
    assert sorted(map(id, found)) == sorted(map(id, (a, b, b[0])))


@pytest.mark.gpu
def test_fused_linears_call_the_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """float16 layers whose sizes fit, called directly or through autocast, run on the kernel; the others do not."""
    calls = []
    lin = conv_ops.lin
    monkeypatch.setattr(conv_ops, "lin", lambda x, w, *a, **k: calls.append(tuple(w.shape)) or lin(x, w, *a, **k))
    net = _net().cuda().half()
    conv_ops.fuse_linears(net)
    x = torch.randn(3, 70, 72, device="cuda").half()[..., :64]
    net["fits"](x)
    assert not calls  # a tiny product stays on `F.linear`
    monkeypatch.setattr(conv_ops, "_LINEAR_MIN", 0)
    with torch.inference_mode():
        for t, ctx in ((x, False), (x.float(), True)):
            for k, m in net.items():
                ref = F.linear(t.float(), m.weight.float(), m.bias.float())
                ref = ref + 1 if k == "own" else ref.relu() if k == "relu" else ref
                with torch.autocast("cuda", torch.float16, enabled=ctx):
                    got = m(t)
                torch.testing.assert_close(got.float(), ref, rtol=0, atol=2e-2)
        assert net["fits"](x[:0]).shape == (0, 70, 48)
    assert calls == [(48, 64)] * 3  # "fits" twice, "relu" outside autocast


@pytest.mark.gpu
@pytest.mark.parametrize(("k", "n"), [(180, 180), (180, 360), (360, 180), (60, 540), (512, 388), (12, 12)])
def test_linear_pairs_rows_of_8i_plus_4_channels(monkeypatch: pytest.MonkeyPatch, k: int, n: int) -> None:
    """60 / 180-channel layers run on aligned pairs of rows; new weight values are padded again."""
    monkeypatch.setattr(conv_ops, "_LINEAR_MIN", 0)
    monkeypatch.setattr(conv_ops, "_PAIR_MIN", (0, 0))
    monkeypatch.setattr(conv_ops, "_PAIR_ROWS", 16)
    monkeypatch.setattr(conv_ops, "torch_linear", None)  # nothing falls back
    monkeypatch.setattr(conv_ops, "_lin_timed", lambda _: False)  # a Jetson times cuBLAS too
    layer = nn.Linear(k, n).cuda().half()
    layer.bias = nn.Parameter(torch.randn(n + 4, device="cuda").half()[4:])  # a slice at 8 bytes past a multiple of 16
    x = torch.randn(2, 35, k, device="cuda").half()
    for _ in range(2):
        with torch.inference_mode():
            w, b = layer.weight.float(), layer.bias.float()
            got = conv_ops.linear(x, layer.weight, layer.bias)
            torch.testing.assert_close(got.float(), x.float() @ w.T + b, rtol=0, atol=2e-2)
            torch.testing.assert_close(conv_ops.linear(x, layer.weight).float(), x.float() @ w.T, rtol=0, atol=2e-2)
            into = conv_ops.linear(x.view(70, k), layer.weight, layer.bias, out=x.new_empty(70, n))
            assert torch.equal(into, got.view(70, n))
            gelu = conv_ops.linear(x, layer.weight, layer.bias, act=conv_ops.GELU)
            torch.testing.assert_close(gelu.float(), F.gelu(x.float() @ w.T + b), rtol=0, atol=2e-2)
        with torch.no_grad():
            layer.weight.mul_(-0.5)


@pytest.mark.gpu
def test_lin_refuses_unaligned_weights() -> None:
    x, w, b = (torch.zeros(s, device="cuda", dtype=torch.float16) for s in ((8, 64), (8, 64), 12))
    with torch.inference_mode(), pytest.raises(ValueError, match="16 bytes"):
        conv_ops.lin(x, w, b[4:])


@pytest.mark.gpu
def test_small_products_and_patches_of_models_with_graphs(monkeypatch: pytest.MonkeyPatch) -> None:
    """`every`: products of 2 M multiply-adds run on the kernel too; `route_patches`: plain patch embeddings do."""
    calls = []
    monkeypatch.setattr(conv_ops, "_lin_timed", lambda _: False)  # a Jetson launches the paths it times too
    monkeypatch.setattr(cudnn_hacc.CudnnHalfConv, "_fused_wins", lambda *_, **__: True)
    for name in ("lin", "conv_fused"):
        fn = getattr(conv_ops, name)
        monkeypatch.setattr(conv_ops, name, lambda *a, fn=fn, name=name, **k: calls.append(name) or fn(*a, **k))
    net = nn.ModuleDict(
        {
            "a": nn.Linear(128, 128),
            "b": nn.Linear(128, 8),
            "patches": nn.Conv2d(3, 96, 8, 8),
            "unbiased": nn.Conv2d(3, 96, 8, 8, bias=False),
            "large": nn.Conv2d(3, 96, 32, 32),
            "valid": nn.Conv2d(3, 96, 8, 8, padding="valid"),
            "padded": nn.Conv2d(3, 96, 8, 8, padding=2),
            "stem": nn.Conv2d(3, 8, 3),
        }
    )
    net.cuda().half()
    conv_ops.fuse_linears(net, every=True)
    cudnn_hacc.route_patches(net)
    x, image = (torch.randn(s, device="cuda", dtype=torch.float16) for s in ((200, 128), (2, 3, 40, 56)))
    with torch.inference_mode():
        for m in net.values():
            v = x if isinstance(m, nn.Linear) else image
            plain = F.linear if v is x else functools.partial(F.conv2d, stride=m.stride, padding=m.padding)
            ref = plain(v.float(), m.weight.float(), None if m.bias is None else m.bias.float())
            torch.testing.assert_close(m(v).float(), ref, rtol=0, atol=2e-2)
    assert calls == ["lin"] + ["conv_fused"] * 5
