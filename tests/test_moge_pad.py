"""MoGe kernels mode: `dpt_fused`'s replicate-padded outputs, the padded stacks, the neck's view-plane uv tables."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks.depth.models.moge.model import _FusedStack, _relu_pad, uv_tables, view_plane_uv
from fastforks.depth.models.moge.net import ConvStack
from fastforks.kernels import dpt_fused

GRIDS = [(1, 9, 13), (2, 1, 5), (1, 6, 1), (1, 37, 49)]


def _pad(x: torch.Tensor) -> torch.Tensor:
    return F.pad(x.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate").permute(0, 2, 3, 1).contiguous()


def _randn(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, device="cuda").half()


@pytest.mark.parametrize("shape", [(1, 5, 7, 3), (2, 1, 6, 4), (1, 6, 1, 4), (1, 1, 1, 2), (1, 2, 2, 8)])
def test_relu_pad_matches_replicate(shape: tuple[int, int, int, int]) -> None:
    x = torch.randn(shape).half()
    assert torch.equal(_relu_pad(x), _pad(x.clamp_min(0)))


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w"), GRIDS)
@pytest.mark.parametrize(("c", "k"), [(32, 64), (64, 128), (16, 16)])
@torch.inference_mode()
def test_conv_padded_outputs_are_bit_equal(b: int, h: int, w: int, c: int, k: int) -> None:
    torch.manual_seed(h * w + c)
    lib = dpt_fused.load(torch.device("cuda"))
    x, res = _pad(_randn(b, h, w, c)), _randn(b, h, w, k)
    wt, bias = _randn(k, 3, 3, c) * 0.1, _randn(k)
    expected = _pad(lib.conv(x, wt, bias).relu())
    padded = torch.empty_like(expected)
    assert lib.conv(x, wt, bias, padded=padded) is padded
    assert torch.equal(padded, expected)
    ref = lib.conv(x, wt, bias, res=res)
    assert lib.conv(x, wt, bias, res=res, out=res, padded=padded) is res  # in place, as the residual blocks
    assert torch.equal(res, ref)
    assert torch.equal(padded, _pad(ref.relu()))
    with pytest.raises(ValueError, match="padded"):
        lib.conv(x, wt, bias, padded=res)


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w"), GRIDS)
@pytest.mark.parametrize("align_corners", [False, True])
@torch.inference_mode()
def test_resamplers_padded_outputs_are_bit_equal(b: int, h: int, w: int, *, align_corners: bool) -> None:
    torch.manual_seed(h + w)
    lib = dpt_fused.load(torch.device("cuda"))
    x, size = _randn(b, h, w, 64), (2 * h, 2 * w)
    expected = _pad(lib.bilinear(x, size, align_corners=align_corners))
    assert torch.equal(lib.bilinear(x, size, align_corners=align_corners, padded=True), expected)
    wg, bg = _randn(2 * 2 * 32, 64) * 0.1, _randn(2 * 2 * 32)
    expected = _pad(lib.gemm(x, wg, bg, shuffle=(h, w, 2, 2)))
    assert torch.equal(lib.gemm(x, wg, bg, shuffle=(h, w, 2, 2), padded=True), expected)


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w"), [(1, 5, 7), (2, 1, 3)])
@torch.inference_mode()
def test_moge_stack_matches_the_network(b: int, h: int, w: int) -> None:
    """Neck levels and head: residual blocks, both resamplers, a level without blocks."""
    torch.manual_seed(b * h * w)
    dev = torch.device("cuda")
    cs = ConvStack([64, 32, 16], [64, 32, 16], [None, None, 8], ["conv_transpose", "bilinear"], [2, 1, 0]).eval()
    stack, cs = _FusedStack(cs, dpt_fused.load(dev), dev), cs.to(dev)
    levels = [_randn(b, h << i, w << i, c) for i, c in enumerate((64, 32, 16))]
    want = cs([t.permute(0, 3, 1, 2).float() for t in levels])[-1].permute(0, 2, 3, 1)
    torch.testing.assert_close(stack.head(levels), want, rtol=1e-2, atol=1e-2)


def test_uv_tables_are_the_necks_uv_conv() -> None:
    """Level i: the 1x1 conv of the view plane at (rows, cols) << i, fp16 NHWC per item, fresh per call."""
    torch.manual_seed(0)
    rows, cols, a, b = 5, 7, 1.49, 2
    convs = [(torch.randn(8, 2), torch.randn(8)) for _ in range(3)]
    got = uv_tables(convs, (rows, cols), a, b, torch.device("cpu"))
    for i, ((w, bias), t) in enumerate(zip(convs, got, strict=True)):
        uv = view_plane_uv(cols << i, rows << i, a, "cpu")
        want = F.conv2d(uv.permute(2, 0, 1)[None], w[:, :, None, None], bias).permute(0, 2, 3, 1).half()
        torch.testing.assert_close(t, want.expand(b, -1, -1, -1), rtol=1e-3, atol=1e-3)  # fp32 order: <= 1 fp16 ulp
    again = uv_tables(convs, (rows, cols), a, b, torch.device("cpu"))
    assert all(x.data_ptr() != y.data_ptr() for x, y in zip(got, again, strict=True))  # the neck writes into them
