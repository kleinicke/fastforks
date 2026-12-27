"""BEN2: the card and the vendored network's fastforks changes (einops-free rearranges, attention without weights)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from fastforks import matting
from fastforks._core import registry
from fastforks.matting.models.ben2.net import ben2
from fastforks.shared.cnn_kernels import up_deconv


def test_card() -> None:
    card, variant = registry.cards("matting")["ben2"]
    assert variant.outputs == ("alpha",)
    assert card.licence.code == card.licence.weights == "MIT"
    assert "ben2" in matting.list_models()


def test_patches() -> None:
    """`b c (hg h) (wg w) <-> (hg wg b) c h w` (hg = wg = 2) as einops: grid row, grid column, then batch."""
    x = torch.arange(2 * 3 * 4 * 6, dtype=torch.float32).reshape(2, 3, 4, 6)
    got = ben2.image2patches(x)
    want = torch.cat([x[:, :, i * 2 : i * 2 + 2, j * 3 : j * 3 + 3] for i in range(2) for j in range(2)])
    assert torch.equal(got, want)
    assert torch.equal(ben2.patches2image(got), x)


@pytest.mark.slow
def test_attention_without_weights() -> None:
    """MCLM / MCRM with `need_weights=False` = upstream's default (weights computed, then dropped)."""
    torch.manual_seed(0)
    for m, args in ((ben2.MCLM(16, 1, [1, 4, 8]), (torch.randn(4, 16, 8, 8), torch.randn(1, 16, 8, 8))),
                    (ben2.MCRM(16, 1, [2, 4, 8]), (torch.randn(5, 16, 8, 8),))):  # fmt: skip
        m.eval()
        got = m(*args)
        calls: list[int] = []
        for a in m.attention:
            a.forward = lambda *x, _o=a.forward, _c=calls, **k: _c.append(1) or _o(*x, **{**k, "need_weights": True})
        want = m(*args)
        assert len(calls) == len(m.attention)
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_up_deconv_is_nearest_2x_then_the_conv() -> None:
    torch.manual_seed(0)
    conv = nn.Conv2d(6, 5, 3, padding=1).double()
    x = torch.randn(2, 6, 7, 9, dtype=torch.float64)
    d = up_deconv(conv)
    want = conv(F.interpolate(x, scale_factor=2, mode="nearest"))
    torch.testing.assert_close(d(x), want, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="3x3 stride-1"):
        up_deconv(nn.Conv2d(6, 5, 3, padding=1, stride=2))


def test_folded_shallow_maps() -> None:
    """The 3 x 3 conv and its bilinear reductions to 1 / 2 and 1 / 4 as one strided conv each."""
    torch.manual_seed(0)
    net = nn.Module()
    conv = nn.Conv2d(3, 5, 3, padding=1).double()
    net.shallow = nn.Sequential(conv)
    ben2.fold_shallow(net)
    x = torch.randn(2, 3, 16, 24, dtype=torch.float64)
    for name, size in (("shallow_mid", (8, 12)), ("shallow_low", (4, 6))):
        want = F.interpolate(conv(x), size=size, mode="bilinear")
        torch.testing.assert_close(net.get_submodule(name)(x), want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("normalize", [False, True])
def test_position_grid_matches_pixel_centers(*, normalize: bool) -> None:
    position = ben2.PositionEmbeddingSine(num_pos_feats=16, normalize=normalize, temperature=400)
    filled = torch.ones(2, 3, 7)
    axes = []
    for dim in (1, 2):
        coords = filled.cumsum(dim)
        if normalize:
            coords = (coords - 0.5) / (coords.narrow(dim, -1, 1) + 1e-6) * (2 * torch.pi)
        phase = coords[..., None] / (400 ** (2 * (torch.arange(16).float() // 2) / 16))
        axes.append(torch.stack((phase[..., ::2].sin(), phase[..., 1::2].cos()), dim=-1).flatten(-2))
    assert torch.equal(position(2, 3, 7), torch.cat(axes, dim=-1).permute(0, 3, 1, 2))
