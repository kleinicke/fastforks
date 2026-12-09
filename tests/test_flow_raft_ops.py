"""`flow._raft` (shared by RAFT, SEA-RAFT, FlowSeek, ReCoVER) against direct definitions."""

import pytest
import torch
import torch.nn.functional as F

from fastforks.flow._raft import convex_upsample, corr_lookup, corr_pyramid


@pytest.mark.parametrize("factor", [2, 4, 8])
def test_convex_upsample_is_the_weighted_neighbourhood(factor: int) -> None:
    """Output pixel (y * k + i, x * k + j) = k * sum over the 3x3 neighbours of (y, x) of softmax weights times flow."""
    torch.manual_seed(0)
    b, c, h, w = 2, 2, 5, 7
    flow, mask = torch.randn(b, c, h, w), torch.randn(b, 9 * factor * factor, h, w)
    got = convex_upsample(flow, mask, factor)
    pad = F.pad(flow, (1, 1, 1, 1))
    weights = torch.softmax(mask.view(b, 9, factor, factor, h, w), dim=1)
    want = torch.zeros(b, c, h * factor, w * factor)
    for n in range(9):
        dy, dx = divmod(n, 3)
        near = pad[:, :, dy : dy + h, dx : dx + w]  # [B, C, h, w]
        part = weights[:, n][:, None] * near[:, :, None, None]  # [B, C, k, k, h, w]
        want += factor * part.permute(0, 1, 4, 2, 5, 3).reshape(b, c, h * factor, w * factor)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_corr_lookup_reads_the_pyramid_at_integer_offsets() -> None:
    """Level l holds fmap1 . (fmap2 halved l times) / sqrt(C); at integer centres the windows are plain reads."""
    torch.manual_seed(0)
    b, c, h, w, levels, radius = 1, 16, 6, 8, 3, 1
    fmap1, fmap2 = torch.randn(b, c, h, w), torch.randn(b, c, h, w)
    pyramid = corr_pyramid(fmap1, fmap2, levels)
    assert [p.shape[-2:] for p in pyramid] == [(6, 8), (3, 4), (1, 2)]
    want0 = torch.einsum("bchw,bcyx->bhwyx", fmap1, fmap2) / c**0.5
    torch.testing.assert_close(pyramid[0].view(b, h, w, h, w), want0, rtol=1e-5, atol=1e-5)
    coords = torch.stack(torch.meshgrid(torch.arange(w), torch.arange(h), indexing="xy"))[None].float()
    windows = corr_lookup(pyramid[:1], coords, radius)  # [B, 9, h, w], window index = (dx + r) * side + (dy + r)
    side = 2 * radius + 1
    for y, x in ((2, 3), (4, 6)):
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                i = (dx + radius) * side + (dy + radius)
                torch.testing.assert_close(windows[0, i, y, x], want0[0, y, x, y + dy, x + dx], rtol=1e-5, atol=1e-5)
