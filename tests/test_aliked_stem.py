"""`aliked_stem`: ALIKED-n16's float32 stem and score head kernels against a float64 reference and the module path."""

import copy

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import aliked_stem
from fastforks.shared.aliked import ALIKED, lazy
from fastforks.shared.aliked.net.aliked import InputPadder
from fastforks.shared.deform_conv import modulated_deform_conv


def _require() -> None:
    try:
        aliked_stem.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("aliked_stem binary not built")


def _net(seed: int) -> ALIKED:
    torch.manual_seed(seed)
    net = ALIKED(modulated_deform_conv, model_name="aliked-n16")
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.weight.uniform_(0.5, 1.5)
                m.bias.normal_(0, 0.2)
                m.running_mean.normal_(0, 0.2)
                m.running_var.uniform_(0.5, 2)
    net.describe = False
    return net.eval().cuda()


def _err(got: torch.Tensor, want: torch.Tensor) -> float:
    return ((got.double() - want).abs().max() / want.abs().max().clamp_min(1e-30)).item()


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w"), [(1, 64, 64), (2, 75, 101), (1, 20, 30), (1, 97, 33)])
def test_stem_and_score_vs_float64(b: int, h: int, w: int) -> None:
    _require()
    net = _net(h * w)
    net64 = copy.deepcopy(net).double()
    image = torch.rand(b, 3, h, w, device="cuda", generator=torch.Generator(device="cuda").manual_seed(h + w))
    left, right, top, bottom = InputPadder(h, w, 32)._pad
    size = (h + top + bottom, w + left + right)
    stem_p, head_p = aliked_stem.pack(net)
    pooled, first = aliked_stem.stem(image, stem_p, (top, left), size)
    with torch.no_grad():
        x1 = net64.block1(InputPadder(h, w, 32).pad(image.double()))
        w0 = net64.score_head[0].weight
        first64 = F.conv2d(net64.gate(net64.conv1(x1)), w0[:, :32])
        assert _err(pooled, net64.pool2(x1)) < 2e-6
        assert _err(first, first64) < 2e-6
        g = torch.Generator(device="cuda").manual_seed(b)
        terms = tuple(torch.randn(b, 8, size[0] // s, size[1] // s, device="cuda", generator=g) for s in (2, 8, 32))
        got = aliked_stem.score(first, terms, head_p, (top, left), (h, w))
        s = first.double()
        for t, up in zip(terms, (net64.upsample2, net64.upsample8, net64.upsample32), strict=True):
            s = s + up(t.double())
        want = InputPadder(h, w, 32).unpad(torch.sigmoid(net64.score_head[1:](s)))
    assert got.shape == want.shape == (b, 1, h, w)
    assert (got.double() - want).abs().max().item() < 1e-5


@pytest.mark.gpu
@pytest.mark.parametrize(("h", "w"), [(75, 101), (128, 96)])
def test_fused_detection_maps(h: int, w: int) -> None:
    """`lazy.fuse_stem`'s score map and NMS input against `lazy.install`'s float32 path (TF32 off)."""
    _require()
    net = _net(7)
    lazy.install(net)
    fused = copy.deepcopy(net)
    lazy.fuse_stem(fused)
    image = torch.rand(1, 3, h, w, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3))
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            *_, want, _ = net.detection_maps(image)
            *levels, got, nms = fused.detection_maps(image)
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
    assert len(levels) == 3
    assert got.shape == want.shape == (1, 1, h, w)
    assert (got - want).abs().max().item() < 1e-5
    assert torch.equal(nms, lazy.simple_nms(got, net.dkd.radius))


def test_fuse_stem_rejects_descriptors() -> None:
    net = ALIKED(modulated_deform_conv, model_name="aliked-n16")
    with pytest.raises(NotImplementedError):
        lazy.fuse_stem(net)  # describe=True: SDDH reads the first level
