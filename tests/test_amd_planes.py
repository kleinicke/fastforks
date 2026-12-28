"""Large 3 x 3 convs on AMD GPUs: MIOpen's channels-first kernels between our two layout changes."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks._optimize import conv_ops
from fastforks.kernels import fvm_conv

CL = torch.channels_last


@pytest.mark.parametrize(
    ("x", "w", "miopen"),
    [
        ((1, 256, 100, 152), (256, 256, 3, 3), True),
        ((1, 384, 248, 368), (256, 384, 3, 3), True),
        ((1, 512, 25, 38), (512, 512, 3, 3), False),  # few pixels
        ((1, 64, 400, 608), (64, 64, 3, 3), False),  # few channels
    ],
)
def test_choice(x: tuple[int, ...], w: tuple[int, ...], *, miopen: bool) -> None:
    """The faster one of the measured shapes."""
    assert fvm_conv.fits_miopen(x, w) == miopen


@pytest.mark.skipif(torch.version.hip is not None, reason="AMD build of PyTorch")
def test_other_gpus_keep_their_kernels() -> None:
    """Without ROCm it never answers, however large the conv."""
    x, w = torch.empty(1, 256, 100, 152, device="meta"), torch.empty(256, 256, 3, 3, device="meta")
    assert fvm_conv.miopen_conv(x.to(memory_format=CL), w.to(memory_format=CL), (1, 1), (1, 1)) is None


@pytest.mark.gpu
@pytest.mark.skipif(torch.version.hip is None, reason="needs an AMD GPU")
@pytest.mark.parametrize("size", [(1, 64, 64), (2, 40, 60), (3, 33, 47), (2, 1, 5), (1, 9, 9)])
@pytest.mark.parametrize(("c", "k"), [(64, 128), (72, 40), (8, 200)])
def test_agrees_with_pytorch(size: tuple[int, int, int], c: int, k: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every term, batches, numbers of pixels that are no multiple of 8, outputs into a slice."""
    monkeypatch.setattr(fvm_conv, "fits_miopen", lambda *_: True)
    (n, h, wide), g = size, torch.Generator("cuda").manual_seed(0)
    x = torch.randn(n, c, h, wide, device="cuda", generator=g).half().contiguous(memory_format=CL)
    w = (torch.randn(k, c, 3, 3, device="cuda", generator=g) * 0.1).half().contiguous(memory_format=CL)
    bias, res = torch.randn(k, device="cuda", generator=g).half(), torch.randn(n, k, h, wide, device="cuda").half()
    scale, shift = torch.rand(2, k, device="cuda", generator=g) + 0.5
    res = res.contiguous(memory_format=CL)
    y = F.conv2d(x.float(), w.float(), None, 1, 1)
    want = ((y + bias.view(-1, 1, 1)) * scale.view(-1, 1, 1) + shift.view(-1, 1, 1) + res).relu()
    wider = torch.full((n, k + 16, h, wide), 7.0, device="cuda").half().contiguous(memory_format=CL)
    args = (1, 1), (1, 1), 1
    got = conv_ops.conv_fused(x, w, bias, res, *args, scale=scale, shift=shift)
    conv_ops.conv_fused(x, w, bias, res, *args, scale=scale, shift=shift, out=wider[:, 8:-8])
    assert (got.float() - want).abs().max() < 0.03
    assert torch.equal(wider[:, 8:-8], got)
    assert (wider[:, :8] == 7).all()
    assert (wider[:, -8:] == 7).all()
    plain = conv_ops.conv_fused(x, w, None, None, (1, 1), (1, 1), 0)
    assert (plain.float() - y).abs().max() < 0.03
