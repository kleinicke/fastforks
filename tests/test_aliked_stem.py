"""`aliked_stem`: ALIKED-n16's stem and score head kernels against a float64 reference and the module path."""

import copy

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import aliked_stem
from fastforks.shared.aliked import ALIKED, lazy
from fastforks.shared.aliked.net.aliked import InputPadder
from fastforks.shared.cuda_graphs import count_replays, graph_request
from fastforks.shared.deform_conv import modulated_deform_conv


def _require() -> None:
    try:
        aliked_stem.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("aliked_stem binary not built")


def _net(seed: int, *, fp16: bool = False) -> ALIKED:
    """A random ALIKED-n16 as FlexGlue's (float32, no descriptors) or LightGlue's (`fp16`: float16 with descriptors)."""
    torch.manual_seed(seed)
    net = ALIKED(modulated_deform_conv, model_name="aliked-n16")
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.weight.uniform_(0.5, 1.5)
                m.bias.normal_(0, 0.2)
                m.running_mean.normal_(0, 0.2)
                m.running_var.uniform_(0.5, 2)
    net.describe = net.fp16 = fp16
    net = net.eval().cuda()
    return net.to(memory_format=torch.channels_last) if fp16 else net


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


def _fp16_close(got: torch.Tensor, want: torch.Tensor) -> bool:
    """`got` is `want` rounded to float16: within one float16 step (the float32 sum may round to the other side)."""
    return bool(((got.double() - want).abs() <= want.abs() * 2**-10 + want.abs().max() * 1e-5).all())


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w"), [(1, 64, 64), (2, 75, 101), (1, 97, 33)])
def test_stem_fine_vs_float64(b: int, h: int, w: int) -> None:
    """`stem_fine`: `stem`'s score term bit for bit, its pool rounded to float16, the first level within float16."""
    _require()
    net = _net(h * w)
    net64 = copy.deepcopy(net).double()
    image = torch.rand(b, 3, h, w, device="cuda", generator=torch.Generator(device="cuda").manual_seed(h + w))
    left, right, top, bottom = InputPadder(h, w, 32)._pad
    size = (h + top + bottom, w + left + right)
    stem_p, _ = aliked_stem.pack(net)
    pooled, first = aliked_stem.stem(image, stem_p, (top, left), size)
    pooled16, first16, fine = aliked_stem.stem_fine(image, stem_p, (top, left), size)
    for x, c, s in ((pooled16, 16, 2), (fine, 32, 1)):
        assert x.dtype == torch.float16
        assert x.shape == (b, c, size[0] // s, size[1] // s)
        assert x.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(first16, first)
    assert torch.equal(pooled16, pooled.half())
    with torch.no_grad():
        x1 = net64.block1(InputPadder(h, w, 32).pad(image.double()))
        assert _fp16_close(fine, net64.gate(net64.conv1(x1)))


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w"), [(1, 75, 101), (2, 128, 96)])
def test_fused_detection_maps_fp16(b: int, h: int, w: int) -> None:
    """LightGlue's float16 ALIKED: `fuse_stem`'s maps against the float32 path (TF32 off), and its graph replay.

    The fused path computes the first level in float32 and rounds it to float16; the coarse levels and their score
    terms run under float16 autocast in both float16 paths, so the fused score map is at least as close to the float32
    one as the unfused float16 path's (which also runs block1 and the first level in float16).
    """
    _require()
    net16 = _net(11, fp16=True)
    lazy.install(net16)
    net32 = copy.deepcopy(net16)
    net32.fp16 = False
    fused = copy.deepcopy(net16)
    lazy.fuse_stem(fused)
    image = torch.rand(b, 3, h, w, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3))
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            fine32, *_, want, _ = net32.detection_maps(image)
            *_, unfused, _ = net16.detection_maps(image)
            got = fused.detection_maps(image)
            lazy.graph_maps(fused)
            with count_replays() as replays:
                for _ in range(3):  # eager, capture + replay, replay
                    with graph_request(allow_replay=True):
                        replayed = [x.clone() for x in fused.detection_maps(image)]
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
    fine, *levels, score, nms = got
    assert len(levels) == 3
    assert all(x.dtype == torch.float16 for x in (fine, *levels))
    assert _fp16_close(fine, fine32.double())
    assert score.shape == want.shape == (b, 1, h, w)
    err, err_unfused = ((x - want).abs().max().item() for x in (score, unfused))
    assert err <= max(err_unfused, 1e-4)
    assert torch.equal(nms, lazy.simple_nms(score, net16.dkd.radius))
    assert replays[0] >= 1
    assert torch.equal(replayed[0], fine)
    assert (replayed[-2] - score).abs().max().item() < 1e-3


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


@pytest.mark.parametrize(("fp16", "describe"), [(False, True), (True, False)])
def test_fuse_stem_rejects_other_precisions(fp16: bool, describe: bool) -> None:  # noqa: FBT001 - parametrized
    """Covered: float32 without descriptors (FlexGlue) and float16 with them (LightGlue)."""
    net = ALIKED(modulated_deform_conv, model_name="aliked-n16")
    net.fp16, net.describe = fp16, describe
    with pytest.raises(NotImplementedError):
        lazy.fuse_stem(net)
