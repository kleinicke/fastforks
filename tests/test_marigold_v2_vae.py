"""Marigold V2 VAE: the low-memory RMS norm and the row-banded convolutions against their full-size forms (CPU)."""

import pytest
import torch
import torch.nn.functional as F

import fastforks.depth
from fastforks.depth.models.marigold_v2.net import vae as V
from fastforks.depth.models.marigold_v2.net.nf4 import NF4Linear
from fastforks.shared import host_blocks


def _vae(c: int, *, bands: bool) -> V.VAE2D:
    t = {
        "vae.latents_mean": torch.zeros(16),
        "vae.latents_std": torch.ones(16),
        "vae.n.gamma": torch.rand(c, 1, 1) + 0.5,
        "vae.c.weight": torch.randn(c, c, 3, 3) / (3 * c**0.5),
        "vae.c.bias": torch.randn(c),
    }
    return V.VAE2D(t, bands=bands)


def test_norm_is_upstreams():
    torch.manual_seed(0)
    v = _vae(24, bands=False)
    x = torch.randn(1, 24, 9, 13).bfloat16()
    gamma = v.t("n.gamma")
    ref = F.normalize(x.float(), dim=1).to(x.dtype) * (24**0.5) * gamma
    assert torch.equal(v.norm(x, "n"), ref)
    assert torch.equal(v.norm(x, "n", silu=True), F.silu(ref))


@pytest.mark.parametrize("up", [False, True])
def test_conv_bands(monkeypatch, up):
    torch.manual_seed(0)
    x = torch.randn(1, 8, 21, 11).bfloat16()
    full = _vae(8, bands=False)
    ref = full.conv(F.interpolate(x, scale_factor=2.0, mode="nearest-exact") if up else x, "c")
    monkeypatch.setattr(V, "_BAND", 1)  # the minimum band: 8 rows
    got = _vae(8, bands=True)
    got.load_state_dict(full.state_dict())
    torch.testing.assert_close(got.conv(x, "c", up=up), ref, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("stream", [True, False])
def test_independent_images_share_expansions(monkeypatch: pytest.MonkeyPatch, *, stream: bool) -> None:
    """Resizing and exact masking must match separate public calls, even for a short final group."""
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    if not stream and free < 11 * 2**30:
        pytest.skip("Resident Marigold V2 needs room for all 60 blocks")
    model = fastforks.depth.load(
        "marigold-v2-depth", mode="kernels", device="cuda", stream=stream, long_side=128, exact_mask=True
    )
    images = torch.rand(9, 3, 321, 481, generator=torch.Generator().manual_seed(7))
    expansions = 0
    dequant = NF4Linear.dequant
    assert dequant is not None

    def track_expansion(layer: NF4Linear) -> torch.Tensor:
        nonlocal expansions
        if layer is not model._runner.net.dit.img_in:
            expansions += 1
        return dequant(layer)

    monkeypatch.setattr(NF4Linear, "dequant", track_expansion)
    serial = torch.stack([model(image).depth for image in images])
    per_image = expansions // len(images)
    assert per_image > 0
    expansions = 0
    uploads = []
    upload = host_blocks.HostBlocks._upload

    def track(group: host_blocks.HostBlocks, i: int, j: int) -> None:
        uploads.append(i)
        upload(group, i, j)

    monkeypatch.setattr(host_blocks.HostBlocks, "_upload", track)
    assert torch.equal(serial[:5], model(images[:5]).depth)
    assert expansions == per_image
    assert len(uploads) == (len(model._streamed_blocks[0]) if stream else 0)
    expansions = 0
    uploads.clear()
    assert torch.equal(serial, model(images).depth)
    if stream:
        assert len(uploads) == 2 * len(model._streamed_blocks[0])
    else:
        assert not uploads
    assert expansions == 2 * per_image
