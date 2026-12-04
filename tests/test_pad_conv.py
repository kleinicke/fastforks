"""`pad_conv`: dpt_fused's conv / deconvolution GEMM / bilinear writing replicate-padded (and ReLU'd) maps are
bit-equal to the `dpt_fused` result + MoGe's `_pad` copy pass, per kernel and for whole MoGe ConvStacks (neck levels
and head, residual blocks, both resamplers, a level without blocks, 1-pixel-wide grids)."""

import pytest
import torch

from fastforks.depth.models.moge.model import _FusedStack, _pad
from fastforks.depth.models.moge.net import ConvStack
from fastforks.kernels import dpt_fused, pad_conv
from fastforks.kernels.dpt_fused import ACT_RELU

pytestmark = pytest.mark.gpu
GRIDS = [(1, 9, 13), (2, 1, 5), (1, 6, 1), (1, 37, 49)]


def _libs() -> tuple[dpt_fused.DptFused, pad_conv.PadConv]:
    dev = torch.device("cuda")
    return dpt_fused.load(dev), pad_conv.load(dev)


def _randn(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, device="cuda").half()


@pytest.mark.parametrize(("b", "h", "w"), GRIDS)
@pytest.mark.parametrize(("c", "k"), [(32, 64), (64, 128), (16, 16)])
@torch.inference_mode()
def test_conv_padded_outputs_are_bit_equal(b: int, h: int, w: int, c: int, k: int) -> None:
    torch.manual_seed(h * w + c)
    dk, pk = _libs()
    x, res = _pad(_randn(b, h, w, c), relu=True), _randn(b, h, w, k)
    wt, bias = _randn(k, 3, 3, c) * 0.1, _randn(k)
    expected = _pad(dk.conv(x, wt, bias), relu=True)
    assert torch.equal(pk.conv(x, wt, bias, act=ACT_RELU, padded=True), expected)
    ref = dk.conv(x, wt, bias, res=res)
    y2 = torch.empty_like(expected)
    out = res.clone()
    pk.conv(x, wt, bias, res=out, out=out, y2=y2)  # in place, as the residual blocks
    assert torch.equal(out, ref)
    assert torch.equal(y2, _pad(ref, relu=True))


@pytest.mark.parametrize(("b", "h", "w"), GRIDS)
@torch.inference_mode()
def test_resamplers_padded_outputs_are_bit_equal(b: int, h: int, w: int) -> None:
    torch.manual_seed(h + w)
    dk, pk = _libs()
    x = _randn(b, h, w, 64)
    expected = _pad(dk.bilinear(x, (2 * h, 2 * w), align_corners=False), relu=False)
    assert torch.equal(pk.bilinear(x, (2 * h, 2 * w), align_corners=False), expected)
    wg, bg = _randn(2 * 2 * 32, 64) * 0.1, _randn(2 * 2 * 32)
    expected = _pad(dk.gemm(x, wg, bg, shuffle=(h, w, 2, 2)), relu=False)
    assert torch.equal(pk.gemm(x, wg, bg, shuffle=(h, w, 2, 2)), expected)


@pytest.mark.parametrize(("b", "h", "w"), [(1, 5, 7), (2, 1, 3)])
@torch.inference_mode()
def test_moge_stack_is_bit_equal(b: int, h: int, w: int) -> None:
    torch.manual_seed(b * h * w)
    dk, pk = _libs()
    dev = torch.device("cuda")
    cs = ConvStack([64, 32, 16], [64, 32, 16], [None, None, 8], ["conv_transpose", "bilinear"], [2, 1, 0]).eval()
    old, new = _FusedStack(cs, dk, dev), _FusedStack(cs, dk, dev, pk)
    x = _randn(b, h, w, 64)
    adds = [None, _randn(b, 2 * h, 2 * w, 32), _randn(b, 4 * h, 4 * w, 16)]
    expected = old.levels(x.clone(), adds)
    actual = new.levels(x.clone(), adds)
    for e, a in zip(expected, actual, strict=True):
        assert torch.equal(a, e)
    levels = [_randn(b, h << i, w << i, c) for i, c in enumerate((64, 32, 16))]
    assert torch.equal(new.head(levels), old.head(levels))
