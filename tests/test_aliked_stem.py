"""ALIKED-n16's kernels: `aliked_stem`'s stem and score head against a float64 reference and the module path;
`lazy.fuse_deform`'s `deform_conv` blocks against the float32 model."""

import copy

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import aliked_stem, deform_conv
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


def _require_deform() -> None:
    try:
        deform_conv.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("deform_conv binary not built")


def _err(got: torch.Tensor, want: torch.Tensor) -> float:
    return ((got.double() - want).abs().max() / want.abs().max().clamp_min(1e-30)).item()


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w"), [(1, 64, 64), (2, 75, 101), (1, 20, 30), (1, 97, 33), (1, 230, 130)])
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
        cl = tuple(t.contiguous(memory_format=torch.channels_last) for t in terms)  # LightGlue's terms
        assert torch.equal(aliked_stem.score(first, cl, head_p, (top, left), (h, w)), got)
        s = first.double()
        for t, up in zip(terms, (net64.upsample2, net64.upsample8, net64.upsample32), strict=True):
            s = s + up(t.double())
        want = InputPadder(h, w, 32).unpad(torch.sigmoid(net64.score_head[1:](s)))
    assert got.shape == want.shape == (b, 1, h, w)
    assert (got.double() - want).abs().max().item() < 1e-5


def _mean_err(got: torch.Tensor, want: torch.Tensor) -> float:
    return ((got.double() - want).abs().mean() / want.abs().mean().clamp_min(1e-30)).item()


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w"), [(1, 64, 64), (2, 75, 101), (1, 97, 33), (1, 230, 130)])
def test_stem_fine_vs_float64(b: int, h: int, w: int) -> None:
    """`stem_fine` (tensor cores, float16 operands): its pool, score term and first level are at least as close to a
    float64 network as the float16 autocast module's, in max and in mean error."""
    _require()
    net = _net(h * w)
    net64 = copy.deepcopy(net).double()
    image = torch.rand(b, 3, h, w, device="cuda", generator=torch.Generator(device="cuda").manual_seed(h + w))
    left, right, top, bottom = InputPadder(h, w, 32)._pad
    size = (h + top + bottom, w + left + right)
    stem_p, _ = aliked_stem.pack(net)
    got = aliked_stem.stem_fine(image, stem_p, (top, left), size)
    for x, c, s in ((got[0], 16, 2), (got[2], 32, 1)):
        assert x.dtype == torch.float16
        assert x.shape == (b, c, size[0] // s, size[1] // s)
        assert x.is_contiguous(memory_format=torch.channels_last)
    assert got[1].dtype == torch.float32
    assert got[1].shape == (b, 8, *size)

    def maps(n: ALIKED, x: torch.Tensor) -> tuple[torch.Tensor, ...]:  # pool, first level's score term, first level
        x1 = n.block1(x)
        first = n.gate(n.conv1(x1))
        return n.pool2(x1), F.conv2d(first, n.score_head[0].weight[:, :32]), first

    padded = InputPadder(h, w, 32).pad(image)
    with torch.no_grad():
        want = maps(net64, padded.double())
        with torch.autocast("cuda", dtype=torch.float16):
            auto = maps(net, padded)
    for g, ref, a in zip(got, want, auto, strict=True):
        assert _err(g, ref) <= _err(a, ref)
        assert _mean_err(g, ref) <= _mean_err(a, ref)


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w"), [(1, 16, 16), (2, 48, 32), (1, 32, 112)])
def test_block2_vs_float64(b: int, h: int, w: int) -> None:
    """`block2` (tensor cores, float16 operands): the second level and block3's pool are at least as close to a float64
    network as the float16 autocast module's, in max and in mean error."""
    _require()
    net = _net(h * w + b, fp16=True)
    net64 = copy.deepcopy(net).double()
    g = torch.Generator(device="cuda").manual_seed(h + w)
    pooled = torch.randn(b, 16, h, w, device="cuda", generator=g).half().contiguous(memory_format=torch.channels_last)
    got = aliked_stem.block2(pooled, aliked_stem.pack_block2(net))
    for x, s in zip(got, (1, 4), strict=True):
        assert x.dtype == torch.float16
        assert x.shape == (b, 32, h // s, w // s)
        assert x.is_contiguous(memory_format=torch.channels_last)

    def maps(n: ALIKED, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # second level, block3's input
        x2 = n.block2(x)
        return n.gate(n.conv2(x2)), n.pool4(x2)

    with torch.no_grad():
        want = maps(net64, pooled.double())
        with torch.autocast("cuda", dtype=torch.float16):
            auto = maps(net, pooled)
    for x, ref, a in zip(got, want, auto, strict=True):
        assert _err(x, ref) <= _err(a, ref)
        assert _mean_err(x, ref) <= _mean_err(a, ref)


@pytest.mark.parametrize(
    "pooled",
    [
        torch.zeros(1, 16, 20, 32, dtype=torch.float16).contiguous(memory_format=torch.channels_last),
        torch.zeros(1, 16, 16, 32, dtype=torch.float16),
        torch.zeros(1, 16, 16, 32).contiguous(memory_format=torch.channels_last),
    ],
)
def test_block2_rejects_other_pools(pooled: torch.Tensor) -> None:
    """A float16 channels-last pool with sides that are multiples of 16 only."""
    with pytest.raises(ValueError, match="block2"):
        aliked_stem.block2(pooled, torch.zeros(1, dtype=torch.int32))


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w"), [(1, 75, 101), (2, 128, 96)])
@pytest.mark.parametrize("deform", [False, True])
def test_fused_detection_maps_fp16(b: int, h: int, w: int, *, deform: bool) -> None:
    """LightGlue's float16 ALIKED: `fuse_stem`'s maps against the float32 path (TF32 off), and its graph replay.

    The fused path runs block1, the first level, block2 and the second level with float16 operands where autocast
    rounds, but rounds each activation once; the deeper levels run under float16 autocast in both float16 paths. So
    the fused first and second levels and the score map are at least as close to the float32 ones as the unfused
    float16 path's.
    `deform`: with `fuse_deform` too (LightGlue's kernels mode).
    """
    _require()
    if deform:
        _require_deform()
    net16 = _net(11, fp16=True)
    lazy.install(net16)
    net32 = copy.deepcopy(net16)
    net32.fp16 = False
    fused = copy.deepcopy(net16)
    lazy.fuse_stem(fused)
    if deform:
        lazy.fuse_deform(fused)
    image = torch.rand(b, 3, h, w, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3))
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            fine32, *levels32, want, _ = net32.detection_maps(image)
            fine16, *levels16, unfused, _ = net16.detection_maps(image)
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
    assert _err(fine, fine32.double()) <= _err(fine16, fine32.double())
    assert _err(levels[0], levels32[0].double()) <= _err(levels16[0], levels32[0].double())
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


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w"), [(1, 75, 101), (2, 64, 96), (1, 3, 200), (1, 41, 1), (1, 768, 1024)])
@pytest.mark.parametrize("levels", [0, 16, 2])
def test_nms_equals_simple_nms(b: int, h: int, w: int, levels: int) -> None:
    """`aliked_stem.nms` is `simple_nms` bit for bit: continuous scores, plateaus (`levels` values: ties inside the
    windows, also across the two suppression rounds), zeros and an underflowed -0.0; tiles cut by the border."""
    _require()
    s = torch.rand(b, 1, h, w, device="cuda", generator=torch.Generator(device="cuda").manual_seed(h * w + levels))
    if levels:
        s = (s * levels).floor() / levels
    s[..., ::7, ::5] = 0.0
    s[..., 1::11, ::3] = -0.0
    assert torch.equal(aliked_stem.nms(s), lazy.simple_nms(s, aliked_stem.NMS_RADIUS))


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(1, 1, 8, 8, dtype=torch.float64),
        torch.zeros(1, 2, 8, 8),
        torch.zeros(8, 8),
        torch.zeros(1, 1, 8, 16)[..., ::2],  # not contiguous
    ],
)
def test_nms_rejects_other_layouts(bad: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"aliked_stem\.nms"):
        aliked_stem.nms(bad)


def _blocks(net: ALIKED, pooled: torch.Tensor) -> list[torch.Tensor]:
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=net.fp16):
        return list(lazy._coarse_blocks(net, pooled))


def _rel(got: torch.Tensor, want: torch.Tensor) -> float:
    return ((got.double() - want.double()).norm() / want.double().norm()).item()


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w"), [(1, 75, 101), (2, 128, 96), (1, 16, 208)])
def test_fuse_deform_vs_float32(b: int, h: int, w: int) -> None:
    """`fuse_deform`'s block3 and block4 against the float32 model (TF32 off): as close as autocast's path.

    Both float16 paths run the offsets, the 1 x 1 downsampling and block2 as the same cuDNN convolutions. The kernel
    samples and sums in float32 with the BatchNorm in its epilogue; the plain-PyTorch op rounds the samples, the sums
    and the BatchNorm to float16.
    """
    _require_deform()
    net16 = _net(13, fp16=True)
    net32 = copy.deepcopy(net16)
    net32.fp16 = False
    fused = copy.deepcopy(net16)
    lazy.fuse_deform(fused)
    pooled = torch.randn(b, 16, h, w, device="cuda", generator=torch.Generator(device="cuda").manual_seed(b + h))
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        want, unfused, got = [_blocks(net, pooled) for net in (net32, net16, fused)]
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
    assert torch.equal(got[0], unfused[0])  # block2 is not deformable
    for x, ref, base in zip(got[1:], want[1:], unfused[1:], strict=True):
        assert x.dtype == torch.float16
        assert x.is_contiguous(memory_format=torch.channels_last)
        assert x.shape == ref.shape
        assert _rel(x, ref) <= 1.1 * _rel(base, ref)


@pytest.mark.parametrize(("fp16", "mask"), [(False, False), (True, True)])
def test_fuse_deform_rejects_other_models(*, fp16: bool, mask: bool) -> None:
    """Covered: the float16 ALIKED with maskless deformable convolutions (LightGlue's)."""
    net = ALIKED(modulated_deform_conv, model_name="aliked-n16")
    net.fp16 = fp16
    net.block4.conv2.mask = mask
    with pytest.raises(NotImplementedError, match="deform_conv covers"):
        lazy.fuse_deform(net)
