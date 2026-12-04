"""PP-OCRv6: card, `inference.yml` dictionary parser, SAME-padded convolution and pooling, 1x1 convolution matmuls."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

from fastforks._core import registry
from fastforks.ocr.models.ppocrv6 import net
from fastforks.ocr.models.ppocrv6.model import dictionary

if TYPE_CHECKING:
    from pathlib import Path


def test_card() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("ocr").values() if c.family == "ppocrv6"}
    assert sorted(cards) == ["ppocrv6-medium", "ppocrv6-small", "ppocrv6-tiny"]
    for card, variant in cards.values():
        assert card.licence.code == "Apache-2.0"
        assert card.options["box_threshold"] == 0.6
        assert len(variant.weights) == 5  # det json + params, rec json + params, rec yml
        assert all(w.sha256 and "/resolve/" in w.url for w in variant.weights)


def test_dictionary_plain_quoted_and_unicode_separators(tmp_path: Path) -> None:
    yml = tmp_path / "inference.yml"
    seps = [chr(0x2028), chr(0x85)]  # not line breaks for the dictionary parser
    lines = ["PostProcess:", "  character_dict:", "  - a", "  - 中", "  - ''''", "  - '#'", *[f"  - {c}" for c in seps]]
    yml.write_text("\n".join([*lines, "  - ' '", "Other: 1", ""]), encoding="utf-8")
    assert dictionary(yml) == ["a", "中", "'", "#", *seps, " "]


def test_same_conv_pads_the_larger_half_after() -> None:
    x, w = torch.randn(1, 2, 7, 8), torch.randn(3, 2, 3, 3)
    kw = {"strides": [2, 2], "paddings": [0, 0], "dilations": [1, 1], "groups": 1, "padding_algorithm": "SAME"}
    y = net._conv(x, w, **kw)
    assert y.shape == (1, 3, 4, 4)  # ceil(n / stride)
    # height 7: total pad 2 (1, 1); width 8: total pad 1 (0 before, 1 after)
    ref = F.conv2d(F.pad(x, (0, 1, 1, 1)), w, stride=2)
    torch.testing.assert_close(y, ref)


def test_same_max_pool_ignores_padding() -> None:
    x = -torch.ones(1, 1, 5, 5)
    kw = {"strides": [2, 2], "paddings": [0, 0], "pooling_type": "max", "padding_algorithm": "SAME"}
    y = net._pool(x, [3, 3], global_pooling=False, adaptive=False, ceil_mode=False, **kw)
    assert y.shape == (1, 1, 3, 3)
    assert bool((y == -1).all())  # zero padding would give 0


def test_pointwise_matmul_matches_conv() -> None:
    x, w, b = torch.randn(2, 8, 3, 5), torch.randn(4, 8, 1, 1), torch.randn(1, 4, 1, 1)
    kw = {"strides": [1, 1], "paddings": [0, 0], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"}
    torch.testing.assert_close(net._OPS["pointwise"](x, w, b, **kw), net._conv(x, w, b, **kw))


@pytest.mark.parametrize("act", ["none", "relu", "gelu", "residual"])
def test_pointwise_channels_last_matches_conv(act: str) -> None:
    """The channels-last 1x1 matmul path (`Program.channels_last`) equals conv + activation, channels-last out."""
    x, w, b = torch.randn(2, 8, 3, 5), torch.randn(4, 8, 1, 1), torch.randn(1, 4, 1, 1)
    res = torch.randn(2, 4, 3, 5).contiguous(memory_format=torch.channels_last)
    kw = {"strides": [1, 1], "paddings": [0, 0], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"}
    ref = net._conv(x, w, b, **kw)
    ref = {"none": ref, "relu": ref.relu(), "gelu": F.gelu(ref), "residual": ref + res}[act]
    y = net._OPS["pointwise_act"](x.contiguous(memory_format=torch.channels_last), w, b, res, act=act)
    assert y.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(y, ref)
