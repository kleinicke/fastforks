"""Fast-ACVNet's sampled cost volume in native convolution layout."""

import pytest
import torch

from fastforks.kernels import acv_volume
from fastforks.stereo.models.fast_acvnet.model import norm_correlation_volume, warp
from fastforks.stereo.models.fast_acvnet.net.submodule import (
    context_upsample,
    disparity_regression,
    disparity_variance,
    propagate,
)

CL = torch.channels_last


@pytest.mark.gpu
@pytest.mark.parametrize(("h", "w"), [(13, 23), (32, 40), (33, 129)])
def test_weighted_volume_matches_grid_sampling(h: int, w: int) -> None:
    rng = torch.Generator(device="cuda").manual_seed(53)
    b, c, d = 2, 5, 7
    features = torch.randn(2 * b, c, h, w, device="cuda", dtype=torch.float16, generator=rng)
    indices = torch.randint(0, w + 2, (b, 1, d, h, w), device="cuda", generator=rng)
    attention = torch.randn(b, 1, d, h, w, device="cuda", generator=rng).softmax(2)
    left = features[:b].float().unsqueeze(2) * attention
    right = warp(features[b:], indices[:, 0].float()) * attention
    actual = acv_volume.weighted(features, indices, attention)
    assert actual.is_contiguous(memory_format=torch.channels_last_3d)
    torch.testing.assert_close(actual, torch.cat((left, right), 1).half(), rtol=1e-3, atol=5e-5)


@pytest.mark.parametrize(
    ("shape", "d", "groups"), [((1, 6, 3, 37), 5, 1), ((2, 24, 2, 9), 12, 12), ((1, 4, 2, 70), 33, 2)]
)
def test_norm_correlation_volume_matches_per_disparity_mean(shape: tuple[int, ...], d: int, groups: int) -> None:
    b, c, h, w = shape
    rng = torch.Generator().manual_seed(7)
    fl, fr = (torch.randn(b, c, h, w, generator=rng) for _ in range(2))
    xl, xr = (x.view(b, groups, c // groups, h, w) for x in (fl, fr))
    xl, xr = (x / (x.norm(2, 2, keepdim=True) + 1e-05) for x in (xl, xr))
    expected = torch.zeros(b, groups, d, h, w)
    for i in range(min(d, w)):  # upstream: zero where the disparity leaves the image
        expected[:, :, i, :, i:] = (xl[..., i:] * xr[..., : w - i]).mean(2)
    torch.testing.assert_close(norm_correlation_volume(fl, fr, d, groups), expected, rtol=0, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("shape", "d", "groups"), [((1, 96, 5, 71), 24, 12), ((2, 48, 3, 33), 48, 1), ((1, 48, 2, 9), 25, 6)]
)
def test_norm_corr_kernel_matches_the_volume(shape: tuple[int, ...], d: int, groups: int) -> None:
    rng = torch.Generator(device="cuda").manual_seed(3)
    fl, fr = (torch.randn(shape, device="cuda", generator=rng).half().contiguous(memory_format=CL) for _ in range(2))
    got = acv_volume.norm_corr(fl, fr, d, groups)
    torch.testing.assert_close(got, norm_correlation_volume(fl, fr, d, groups).half(), rtol=1e-3, atol=2e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("conv", [False, True])
def test_gate_is_channel_attention(conv: bool) -> None:  # noqa: FBT001
    rng = torch.Generator(device="cuda").manual_seed(4)
    volume = torch.randn(2, 16, 5, 9, 37, device="cuda", generator=rng).half()
    volume = volume.contiguous(memory_format=torch.channels_last_3d)
    logits = torch.randn(2, 16, 9, 37, device="cuda", generator=rng).half().contiguous(memory_format=CL)
    weight = torch.randn(16, 9, device="cuda", generator=rng) if conv else None
    want = volume.double()  # PyTorch's fp32 conv is less exact than the kernel on a Jetson
    if weight is not None:
        want = torch.nn.functional.conv3d(want, weight.double().view(16, 1, 1, 3, 3), padding=(0, 1, 1), groups=16)
    want = (want * logits.double().sigmoid().unsqueeze(2)).half()
    got = acv_volume.gate(volume, logits, weight)
    assert (got is volume) == (weight is None)
    torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-5)


@pytest.mark.gpu
def test_corr_stem_is_conv_leaky_and_channel_attention() -> None:
    rng = torch.Generator(device="cuda").manual_seed(8)
    volume = torch.randn(2, 1, 10, 9, 131, device="cuda", generator=rng).half()
    weight = torch.randn(8, 1, 3, 3, 3, device="cuda", generator=rng)
    shift = torch.randn(8, device="cuda", generator=rng)
    logits = torch.randn(2, 8, 9, 131, device="cuda", generator=rng).half().contiguous(memory_format=CL)
    want = torch.nn.functional.leaky_relu(torch.nn.functional.conv3d(volume.float(), weight, shift, padding=1))
    want = (want * logits.float().sigmoid().unsqueeze(2)).half()
    torch.testing.assert_close(acv_volume.corr_stem(volume, weight, shift, logits), want, rtol=2e-3, atol=2e-5)


@pytest.mark.gpu
def test_context_up_is_the_superpixel_upsampling() -> None:
    rng = torch.Generator(device="cuda").manual_seed(9)
    logits = torch.randn(2, 9, 28, 44, device="cuda", generator=rng).half()
    low = torch.rand(2, 1, 7, 11, device="cuda", generator=rng) * 48
    want = context_upsample(low, logits.float().softmax(1)) * 4
    torch.testing.assert_close(acv_volume.context_up(logits, low), want, rtol=1e-5, atol=1e-4)


def _topk(prob: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    ind = prob.sort(dim=2, descending=True, stable=True)[1][:, :, :k].sort(2)[0]
    return ind, prob.gather(2, ind)


@pytest.mark.gpu
@pytest.mark.parametrize(("d", "k"), [(48, 24), (64, 1), (64, 64), (5, 3)])
def test_softmax_topk_keeps_the_largest_in_index_order(d: int, k: int) -> None:
    rng = torch.Generator(device="cuda").manual_seed(5)
    cost = torch.randn(2, 1, d, 7, 41, device="cuda", generator=rng).mul(4).half()
    cost[:, :, :, 0] = cost[:, :, :, 0].round()  # ties: the lower index first
    cost[:, :, :, 1] = 1
    ind, val = acv_volume.softmax_topk(cost, k)
    want, prob = _topk(cost.float().softmax(2), k)
    assert torch.equal(ind, want)
    torch.testing.assert_close(val, prob, rtol=1e-5, atol=1e-7)


@pytest.mark.gpu
def test_attention_topk_matches_upstream_propagation() -> None:
    rng = torch.Generator(device="cuda").manual_seed(6)
    b, h, w, d = 2, 12, 40, 48
    cost = torch.randn(b, 1, d // 2, h // 2, w // 2, device="cuda", generator=rng).mul(3).half()
    maps = torch.randn(2 * b, 96, h, w, device="cuda", generator=rng).half().contiguous(memory_format=CL)[:, -48:]
    gamma, beta = 0.02, 1.5
    att = torch.nn.functional.interpolate(cost.float(), [d, h, w], mode="trilinear")
    prob = att.squeeze(1).softmax(1)
    pred = disparity_regression(prob, d).unsqueeze(1)
    variance = propagate(torch.sigmoid(beta + gamma * disparity_variance(prob, d, pred)))
    warped = warp(maps[b:], propagate(pred))
    strength = (maps[:b].float().unsqueeze(2) * warped).mean(1)
    strength = torch.softmax(strength * variance, 1)
    want, val = _topk((propagate(att) * strength.unsqueeze(2)).sum(1, keepdim=True).softmax(2), 24)
    ind, got = acv_volume.attention_topk(cost, maps[:b], maps[b:], d, 24, (gamma, beta))
    same = (ind == want).all(2, keepdim=True).expand_as(ind)
    assert same.float().mean() > 0.99
    torch.testing.assert_close(got[same], val[same], rtol=1e-3, atol=1e-6)
