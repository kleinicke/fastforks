"""Fast-ACVNet's sampled cost volume in native convolution layout."""

import pytest
import torch

from fastforks.kernels import acv_volume
from fastforks.stereo.models.fast_acvnet.model import norm_correlation_volume, warp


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
