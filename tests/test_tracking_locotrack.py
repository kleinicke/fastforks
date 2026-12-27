"""LocoTrack: TF-SAME padding, the ALiBi bias, the batched CMDTop (module and GEMMs), the position encoding, kernels."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fastforks.kernels.locotrack_sample import group_norm_relu, initial_heat, instance_norm_relu, neighborhood
from fastforks.tracking.models.locotrack import model
from fastforks.tracking.models.locotrack.model import CORR_PAD, _cmdtop
from fastforks.tracking.models.locotrack.net.locotrack import (
    SIZE,
    CMDTop,
    _offsets,
    alibi_bias,
    map_coordinates_2d,
    posenc,
    same_conv,
    soft_argmax,
)


@pytest.mark.gpu
@torch.inference_mode()
def test_packed_mixer_reuses_only_the_current_clip_bias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model, "build", lambda _ctx: model.LocoTrack("small"))
    ctx = SimpleNamespace(
        device=torch.device("cuda"),
        mode="kernels",
        dtype="float16",
        variant=SimpleNamespace(ref="locotrack-s@1"),
        user_weights=None,
        user_state=None,
    )
    net = model.Kernels(ctx).net  # ty: ignore[invalid-argument-type]
    assert not net.cmdtop
    assert len(net.cmdtop_dense) == 3
    assert not list(net.torch_pips_mixer.parameters())
    calls = []

    def counted(heads: int, t: int, device: torch.device) -> torch.Tensor:
        calls.append(t)
        return alibi_bias(heads, t, device)

    monkeypatch.setattr(model, "alibi_bias", counted)
    x = torch.randn(4, 8, 854, device="cuda")
    first = net.torch_pips_mixer(x)
    assert torch.equal(net.torch_pips_mixer(x), first)
    net.torch_pips_mixer(x[:, :5])
    assert torch.equal(net.torch_pips_mixer(x), first)
    assert calls == [8, 5, 8]


def test_same_padding_is_tensorflow_same() -> None:
    torch.manual_seed(0)
    conv = same_conv(3, 4, 3, 2)
    x = torch.randn(1, 3, 8, 7)
    # TF SAME, stride 2, k 3: total pad 1 on height 8 (bottom), 2 on width 7 (one each side)
    want = F.conv2d(F.pad(x, (1, 1, 0, 1)), conv.weight, conv.bias, 2)
    torch.testing.assert_close(conv(x), want)
    assert conv(x).shape[-2:] == (math.ceil(8 / 2), math.ceil(7 / 2))


def test_alibi_bias_matches_upstream() -> None:
    heads, t = 4, 5
    bias = alibi_bias(heads, t, torch.device("cpu"))
    i, j = torch.meshgrid(torch.arange(t), torch.arange(t), indexing="ij")
    for h in range(heads // 2):
        slope = 1 / (24 ** (1 / (heads // 2))) ** (h + 1)
        fwd, bwd = bias[h], bias[heads // 2 + h]
        torch.testing.assert_close(fwd[j <= i], (slope * (j - i)[j <= i]).float())
        torch.testing.assert_close(bwd[j >= i], (slope * (i - j)[j >= i]).float())
        assert torch.isneginf(fwd[j > i]).all()
        assert torch.isneginf(bwd[j < i]).all()


def test_cmdtop_batches_both_directions() -> None:
    torch.manual_seed(0)
    m = CMDTop((64, 128), (5, 2), (4, 2)).eval()
    x = torch.randn(3, 7, 7, 7, 7)
    out = m(x)

    def run(y: torch.Tensor) -> torch.Tensor:
        for conv in m.conv:
            y = conv(y)
        return y.mean((2, 3))

    want = torch.cat([run(x.permute(0, 3, 4, 1, 2).reshape(3, 49, 7, 7)), run(x.reshape(3, 49, 7, 7))], -1)
    torch.testing.assert_close(out, want)


def test_posenc_upstream_order() -> None:
    x = torch.tensor([[0.1, -0.2, 0.3, 0.05]])
    out = posenc(x)
    assert out.shape == (1, 84)
    xb = (x[..., None, :] * 2.0 ** torch.arange(10)[:, None]).reshape(1, -1)
    torch.testing.assert_close(out, torch.cat([x, torch.sin(xb), torch.cos(xb)], -1), atol=1e-5, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("strided", [False, True])
def test_local_sampler_matches_grid_sample(dtype: torch.dtype, *, strided: bool) -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    grid = torch.randn(2, 3, 8, 16, 12, device=device, dtype=dtype)
    if strided:
        grid = grid.permute(0, 1, 4, 2, 3).contiguous().permute(0, 1, 3, 4, 2)
    points = torch.randn(2, 9, 3, 2, device=device) * 150 + 128
    points[:, 0] = 0
    points[:, 1] = 256
    points[:, 2] = -600
    yx = (points * points.new_tensor([16 / SIZE, 8 / SIZE])).flip(-1)
    with torch.autocast("cuda", dtype=torch.float16):
        expected = map_coordinates_2d(grid, yx.unsqueeze(3) + _offsets(device)).half()
        actual = neighborhood(grid, points)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if dtype == torch.float16:  # float32 coordinates on the fp16 grid: float32 grid_sample of the same values
        expected = map_coordinates_2d(grid.float(), yx.unsqueeze(3) + _offsets(device)).half()
        torch.testing.assert_close(neighborhood(grid, points, round_xy=False), expected, rtol=0, atol=2e-3)


@pytest.mark.gpu
def test_initial_heat_matches_autocast_path() -> None:
    torch.manual_seed(3)
    device = torch.device("cuda")
    t, n = 3, 5
    hi = torch.randn(t * n, 64, 64, device=device).half()
    lo = torch.randn(t * n, 32, 32, device=device).half()
    conv = torch.nn.Conv2d(2, 1, 3, padding=1).to(device).half()
    points, stats = initial_heat(hi, lo, torch.cat([conv.weight.float().flatten(), conv.bias.float()]), t)
    with torch.autocast("cuda", dtype=torch.float16):
        stack = torch.cat([F.interpolate(lo[:, None], (64, 64), mode="bilinear", align_corners=False), hi[:, None]], 1)
        pos = conv(stack).float()
        want = torch.cat([stack.mean((2, 3)), stack.amax((2, 3)), stack.amin((2, 3))], -1)
    heat = F.softmax(pos.reshape(t * n, -1) * 20, -1).view(t, 1, n, 64, 64).permute(1, 2, 0, 3, 4)
    torch.testing.assert_close(stats, want, rtol=1e-5, atol=1e-5)
    # a conv output one fp16 ulp apart (cuDNN's summation order) moves a point by ~0.02 px after the 20x softmax
    torch.testing.assert_close(points.view(1, n, t, 2), soft_argmax(heat) * 4, rtol=0, atol=0.05)


@pytest.mark.gpu
@pytest.mark.parametrize(("hw", "kernel", "stride"), [((8, 7), 3, 2), ((7, 7), 5, 4), ((2, 2), 2, 2), ((24, 16), 3, 1)])
def test_implicit_padding_matches_same(hw: tuple[int, int], kernel: int, stride: int) -> None:
    from fastforks.tracking._resnet import same_conv  # noqa: PLC0415
    from fastforks.tracking.models.locotrack.net import locotrack  # noqa: PLC0415

    conv = locotrack.same_conv(8, 16, kernel, stride).cuda()
    x = torch.randn(2, 8, *hw, device="cuda").half()
    want = conv(x.float())
    torch.testing.assert_close(same_conv(conv.half(), x).float(), want, rtol=0, atol=5e-3)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("a", "c", "b", "groups"),
    [(1, 64, 16, 8), (4, 64, 4, 8), (2, 128, 2, 32), (1, 128, 1, 4), (1, 128, 1, 8), (1, 64, 4, 4)],
)
def test_group_norm_relu_matches_torch(a: int, c: int, b: int, groups: int) -> None:
    torch.manual_seed(5)
    x = (torch.randn(37, c, a, b, device="cuda") * 3 + 1).half()  # channel-major reference layout
    gamma, beta = torch.randn(c, device="cuda").half(), torch.randn(c, device="cuda").half()
    want = F.group_norm(x.float().view(37, c, -1), groups, gamma.float(), beta.float(), 1e-5).relu().half()
    got = group_norm_relu(x.transpose(1, 2).contiguous().view(37, -1), (groups, gamma, beta, 1e-5), a=a)
    torch.testing.assert_close(got.view(37, a, c, b).transpose(1, 2), want.view(37, c, a, b), rtol=0, atol=4e-3)


_BASE, _SMALL = ((64, 128, 128), (3, 3, 2), (2, 2, 2)), ((64, 128), (5, 2), (4, 2))


@pytest.mark.gpu
@pytest.mark.parametrize("config", [_BASE, _SMALL])
def test_cmdtop_gemms_match_module(config: tuple[tuple[int, ...], ...]) -> None:
    """base (first conv split per output row, the next one's rows reordered) and small (one dense GEMM)."""
    torch.manual_seed(2)
    m = CMDTop(*config).eval().cuda()
    for seq in m.conv:  # non-trivial GroupNorm affine
        torch.nn.init.normal_(seq[1].weight, 1, 0.3)
        torch.nn.init.normal_(seq[1].bias, 0, 0.3)
    x = torch.randn(70, 7, 7, 7, 7, device="cuda")
    corr = F.pad(x.view(70, 49, 49), (0, CORR_PAD - 49)).half()
    got = _cmdtop(m)(corr.view(70, -1))
    with torch.no_grad():
        want = m(x.half().float())
    torch.testing.assert_close(got.float(), want, rtol=0, atol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize(("n", "c", "hw"), [(2, 64, (33, 47)), (3, 128, (128, 128)), (1, 256, (9, 7)), (2, 8, (5, 5))])
def test_instance_norm_relu_matches_torch(n: int, c: int, hw: tuple[int, int]) -> None:
    g = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn(n, c, *hw, device="cuda", generator=g) * 3 + 5).half()
    x = x.contiguous(memory_format=torch.channels_last)
    gamma = torch.randn(c, device="cuda", generator=g)
    beta = torch.randn(c, device="cuda", generator=g)
    want = F.relu(F.instance_norm(x.float(), weight=gamma, bias=beta, eps=1e-5))
    got = instance_norm_relu(x, gamma, beta, 1e-5)
    assert got.is_contiguous(memory_format=torch.channels_last)
    assert (got.float() - want).abs().max() < 4e-3 * max(1.0, want.abs().max().item())
    inplace = x.clone()
    assert instance_norm_relu(inplace, gamma, beta, 1e-5, inplace=True).data_ptr() == inplace.data_ptr()
    assert torch.equal(inplace, got)


@pytest.mark.gpu
def test_instance_norm_relu_rejects_uneven_lanes() -> None:
    """96 channels: 12 lanes a pixel, 256 threads are not whole rows (the statistics pass wrote past shared memory)."""
    x = torch.zeros(1, 96, 4, 4, device="cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
    ones = torch.ones(96, device="cuda")
    with pytest.raises(ValueError, match="C in 8"):
        instance_norm_relu(x, ones, ones, 1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize(("c", "hw"), [(16, 40), (64, 37), (128, 64)])
def test_dense_sampling_matches_the_scalar_kernel(c: int, hw: int) -> None:
    """`sample_half8d_xy32` (the dense thread map) equals `sample_half_xy32` bit for bit, odd map sizes included."""
    from fastforks.kernels import locotrack_sample  # noqa: PLC0415

    lib = locotrack_sample.load(torch.device("cuda"))
    torch.manual_seed(3)
    grid = torch.randn(1, 6, hw, hw, c, device="cuda").half()
    points = torch.rand(1, 9, 6, 2, device="cuda") * 300 - 20
    got = neighborhood(grid, points, round_xy=False)
    want = torch.empty_like(got)
    lib.launch("sample_half_xy32", (7, 54, 1), (32, 8, 1), grid, points, want, 6, hw, hw, c, 9, *grid.stride(), 54)
    assert torch.equal(got, want)


@pytest.mark.gpu
@pytest.mark.parametrize(("c", "add"), [(256, True), (256, False), (128, True), (1024, True)])
def test_add_layer_norm_matches_torch(c: int, *, add: bool) -> None:
    from fastforks.kernels.locotrack_sample import add_layer_norm  # noqa: PLC0415

    torch.manual_seed(7)
    ln = torch.nn.LayerNorm(c, device="cuda")
    with torch.no_grad():
        ln.weight.normal_()
        ln.bias.normal_()
    h = torch.randn(37, 24, c, device="cuda") * 4 + 2
    y = (torch.randn(37, 24, c, device="cuda") * 3).half() if add else None
    want_h = h + y if y is not None else h.clone()
    want = ln(want_h).half()
    got = add_layer_norm(h, y, ln)
    assert torch.equal(h, want_h)  # the residual add is the same float32 add
    torch.testing.assert_close(got, want, rtol=0, atol=4e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("rms", [True, False])
def test_add_norm_has_the_bits_of_separate_passes(*, rms: bool) -> None:
    """TAPNext's rows: the float32 add, `torch_ln`'s norm and the cast in one pass."""
    from fastforks.kernels import torch_ln  # noqa: PLC0415
    from fastforks.kernels.locotrack_sample import add_layer_norm, add_rms_norm  # noqa: PLC0415

    torch.manual_seed(7)
    ln = torch.nn.LayerNorm(768, eps=1e-6, device="cuda")
    h = torch.randn(1, 1281, 768, device="cuda") * 4 + 2
    y = (torch.randn_like(h) * 3).half()
    want_h = h + y
    with torch.inference_mode():
        ln.weight.normal_()
        ln.bias.normal_()
        if rms:
            want = torch_ln.rms_norm(want_h, (768,), ln.weight, 1e-6, every=True)
            got = add_rms_norm(h, y, ln.weight, 1e-6)
        else:
            want = torch_ln.layer_norm(want_h, (768,), ln.weight, ln.bias, 1e-6, every=True)
            got = add_layer_norm(h, y, ln)
    assert torch.equal(h, want_h)
    assert torch.equal(got, want.half())
