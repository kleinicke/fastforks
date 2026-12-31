"""HGNetV2's stem is the same computation with every timm version."""

from __future__ import annotations

import pytest

from fastforks.classification.models.hgnetv2.model import _stem

torch = pytest.importorskip("torch")
hgnet = pytest.importorskip("timm.models.hgnet")


def test_stem_pool_ignores_its_padding() -> None:
    torch.manual_seed(0)
    stem = hgnet.StemV2(3, 8, 8, use_lab=True).eval()
    stem.stem1.lab.bias.data.fill_(-3.0)  # negative values, where a zero padding would win
    x = torch.randn(1, 3, 18, 22)
    with torch.inference_mode():
        y = stem.stem1(x)
        big = torch.nn.functional.pad(y, (0, 1, 0, 1), value=float("-inf"))
        x1 = torch.maximum(
            torch.maximum(big[..., :-1, :-1], big[..., 1:, :-1]), torch.maximum(big[..., :-1, 1:], big[..., 1:, 1:])
        )
        x2 = stem.stem2b(torch.nn.functional.pad(stem.stem2a(torch.nn.functional.pad(y, (0, 1, 0, 1))), (0, 1, 0, 1)))
        want = stem.stem4(stem.stem3(torch.cat([x1, x2], 1)))
        assert y.max() < 0
        assert torch.equal(_stem(stem, x), want)
