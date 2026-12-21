"""The HITNet feature-head kernels (`img_conv3`, `deconv2x2`, `cat_cl`) against PyTorch (GPU; odd sizes, batch 2), and
`hitnet_conv`'s tile choice for dilated convs."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.kernels import current_stream
from fastforks.kernels import hitnet_conv
from fastforks.stereo.models.hitnet import kernels as hitnet_kernels
from fastforks.stereo.models.hitnet.net.hitnet import HITNet

pytestmark = pytest.mark.gpu


@pytest.fixture
def dev():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize(("in_ch", "pads"), [(1, (127.5, 127.5)), (3, (0.0, 255.0))])
def test_feature_head(dev, in_ch, pads):
    """`img_conv3` (padding, gray, scaling, first conv), `deconv2x2` (into the skip concatenation), fused convs."""
    torch.manual_seed(0)
    net = HITNet(in_ch, [16, 16, 24], [8, 16, 32], []).to(dev).eval()
    m = hitnet_kernels.KernelsHITNet(net, dev)
    left, right = (torch.rand(2, 3, 37, 61, device=dev) * 255 for _ in range(2))
    size = (64, 64)
    with torch.no_grad():
        lp = F.pad(left, (0, 3, 0, 27), value=pads[0])
        rp = F.pad(right, (0, 3, 0, 27), value=pads[1])
        want = net.fe(net.prepare(lp, rp))
        got = m.features(left, right, size, pads)
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape
        torch.testing.assert_close(g.float(), w, atol=0.01 * float(w.abs().max()), rtol=0.01)


def test_cat_cl(dev):
    """Up to four fp16 / fp32 parts in any layout -> one fp16 channels-last tensor."""
    parts = [
        torch.randn(2, 8, 5, 7, device=dev).half().contiguous(memory_format=torch.channels_last),
        torch.randn(2, 2, 5, 7, device=dev),
        torch.randn(2, 7, 5, 9, device=dev).half()[..., 1:8],
        torch.randn(2, 1, 5, 7, device=dev),
    ]
    got = hitnet_kernels._cat_cl(hitnet_kernels.hitnet.load(dev), parts)
    assert got.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(got, torch.cat([p.half() for p in parts], 1))


@pytest.mark.parametrize(
    ("c", "k", "hw", "cfg"),
    [
        (32, 32, (96, 120), 13),
        (32, 32, (9, 13), 2),
        (64, 64, (80, 120), 9),
        (128, 128, (70, 70), 8),
        (64, 96, (40, 40), 7),
    ],
)
def test_conv_dilated_tiles(dev, c, k, hw, cfg):
    """Dilated convs run on the optimized-iterator tiles: bit-equal to the library's own (analytic) pick."""
    lib = hitnet_conv.load(dev)
    if lib._sms != 36:  # the cfg column assumes the 36-SM test GPU; equality is checked on any GPU
        cfg = None
    torch.manual_seed(0)
    cl = torch.channels_last
    x = torch.randn(2, c, *hw, device=dev).half().contiguous(memory_format=cl)
    w = (torch.randn(k, c, 3, 3, device=dev) / (9 * c) ** 0.5).half().contiguous(memory_format=cl)
    b = torch.randn(k, device=dev).half()
    for pad, dil in (((2, 2), (2, 2)), ((4, 1), (4, 1)), ((0, 3), (3, 3))):
        shape = (2, k, hw[0] + 2 * pad[0] - 2 * dil[0], hw[1] + 2 * pad[1] - 2 * dil[1])
        res = torch.randn(shape, device=dev).half().contiguous(memory_format=cl)
        got, want = (torch.full(shape, float("nan"), device=dev).half().contiguous(memory_format=cl) for _ in range(2))
        lib.conv(x, w, b, res, got, pad, (1, 1), dil, hitnet_conv.ACT_LEAKY)
        rc = lib.lib.hitnet_conv(
            -1, x.data_ptr(), w.data_ptr(), 2, *hw, c, k, 3, 3, *pad, 1, 1, *dil, b.data_ptr(), res.data_ptr(),
            want.data_ptr(), hitnet_conv.ACT_LEAKY, current_stream(),
        )  # fmt: skip
        assert rc == 0
        assert torch.equal(got, want)
        assert not got.isnan().any()
        if cfg is not None and pad == (2, 2):
            assert lib._cfg(shape[0] * shape[2] * shape[3], k) == cfg


@pytest.mark.parametrize("act", [hitnet_conv.ACT_NONE, hitnet_conv.ACT_LEAKY, hitnet_conv.ACT_RELU])
def test_fp32_legacy_build(dev: torch.device, act: int) -> None:
    """Dilation, overrides and residuals on a binary with FP16 sums only."""
    torch.manual_seed(0)
    layer = torch.nn.Conv2d(8, 8, 3, dilation=2, device=dev).half().eval()
    legacy = Mock(acc32=False)
    conv = hitnet_conv.FusedConv(layer, legacy, acc32=True)
    x = torch.randn(2, 8, 17, 15, device=dev).half().contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        raw = F.conv2d(x, conv.w, conv.b, (2, 1), (2, 2), 2)
        res = torch.randn_like(raw)
        got = conv(x, act=act, res=res, stride=(2, 1), padding=(2, 2))
        want = raw + res
        if act == hitnet_conv.ACT_LEAKY:
            want = F.leaky_relu(want, 0.2)
        elif act == hitnet_conv.ACT_RELU:
            want = want.relu()
        torch.testing.assert_close(got, want, atol=0, rtol=0)
        first = hitnet_conv.FusedConv(layer, legacy, acc32=True, out=1)
        torch.testing.assert_close(first(x, act=hitnet_conv.ACT_NONE), layer(x)[:, :1], atol=0.002, rtol=0.002)
    legacy.conv.assert_not_called()
