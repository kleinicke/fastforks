"""LVFace: the card (non-commercial weights), and the port's network is upstream's `VisionTransformer` head layout."""

from __future__ import annotations

import torch

from fastforks._core import registry
from fastforks.retrieval.models.lvface.model import LVFaceNet, Params


def test_card() -> None:
    card, variant = registry.cards("retrieval")["lvface-b"]
    assert variant.outputs == ("descriptor",)
    assert card.params["dim"] == 512
    assert card.licence.code == "MIT"
    assert card.licence.weights == "LicenseRef-noncommercial"
    assert registry.cards("retrieval")["lvface-t"][1].params["embed"] == 256


def test_network_shapes() -> None:
    """A small random net: 112 x 112 -> 12 x 12 tokens -> the 512-d head; the state-dict keys of upstream's checkpoint."""
    net = LVFaceNet(Params(size=112, dim=512, embed=32, depth=2, heads=4)).eval()
    keys = set(net.state_dict())
    assert {"pos_embed", "mask_token", "patch_embed.proj.weight", "norm.weight", "feature.0.weight"} <= keys
    assert net.pos_embed.shape == (1, 144, 32)
    with torch.no_grad():
        assert net(torch.randn(2, 3, 112, 112)).shape == (2, 512)
