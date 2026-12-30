"""S2M2's network: the memory savings of the portable mode change nothing in its maps."""

from __future__ import annotations

import pytest
import torch

from fastforks.stereo.models.s2m2.net import s2m2


@pytest.mark.gpu
def test_the_encoder_takes_large_images_one_by_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same features as from both images in one batch, the left image's alone at half resolution."""
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)  # its rounding depends on the batch
    torch.manual_seed(0)
    net = s2m2.S2M2(feature_channels=32, dim_expansion=1, num_transformer=1).cuda().eval()
    left, right = torch.rand(2, 1, 3, 64, 96, device="cuda").unbind()
    with torch.inference_mode():
        both = net.extract_feature(left, right)
        monkeypatch.setattr(s2m2, "ONE_BY_ONE", 0)
        alone = net.extract_feature(left, right)
        full = net(left, right)
    assert both[0].shape[0] == 2
    assert both[1].shape[0] == 1
    for a, b in zip(alone, both, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    assert all(t.shape[-2:] == (64, 96) for t in full)
