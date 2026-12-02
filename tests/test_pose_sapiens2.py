"""Sapiens2 pose pieces without weights (CPU): the head names, the UDP crop, DARK-UDP decoding, the flip pairs."""

from __future__ import annotations

import torch

from fastforks._core.labels import label_set
from fastforks.pose._api import SKELETONS
from fastforks.pose.models.sapiens2_pose import model
from fastforks.pose.models.sapiens2_pose.net import Sapiens2Pose
from fastforks.segmentation.models.sapiens2.params import Arch
from fastforks.shared.topdown import FLIP

TINY = Arch(embed_dim=64, depth=18, num_heads=4, grid=(4, 3), deconv=(16, 8), convs=(8, 8, 4), num_classes=7)


def test_network_shapes_and_state_dict_names() -> None:
    torch.manual_seed(0)
    net = Sapiens2Pose(TINY).eval()
    torch.nn.init.normal_(net.backbone.rope_embed.periods, 10, 1)
    keys = set(net.state_dict())
    assert {
        "decode_head.conv_pose.weight",
        "decode_head.deconv_layers.3.weight",
        "decode_head.conv_layers.6.bias",
    } <= keys
    assert not any("conv_seg" in k for k in keys)
    with torch.inference_mode():
        y = net(torch.randn(2, 3, 64, 48))
    assert y.shape == (2, 7, 16, 12)  # heatmaps at a quarter of the crop
    assert bool(torch.isfinite(y).all())


def test_udp_crop_at_unit_scale_copies_the_image() -> None:
    """A box whose crop has one source pixel per step samples the pixels themselves (bicubic at integer positions)."""
    image = torch.randint(0, 256, (1, 3, 40, 30)).float() / 255
    centre, size = torch.tensor([[14.5, 19.5]]), torch.tensor([[29.0, 39.0]])
    crop = model.udp_crop(image, centre, size, 40, 30)
    assert bool(model._source(centre, size, 40, 30)[2].all())
    torch.testing.assert_close(crop[0], (image[0] * 255).round(), atol=0, rtol=0)


def test_udp_crop_shrinks_bilinearly_with_a_zero_border() -> None:
    image = torch.ones(1, 3, 20, 20)
    centre, size = torch.tensor([[10.0, 10.0]]), torch.tensor([[60.0, 80.0]])  # 3 x larger than the crop
    crop = model.udp_crop(image, centre, size, 8, 6)
    assert not bool(model._source(centre, size, 8, 6)[2].any())
    assert crop.shape == (1, 3, 8, 6)
    assert crop[0, :, 0, 0].tolist() == [0.0] * 3  # outside the image
    assert crop[0, :, 4, 3].tolist() == [255.0] * 3  # inside


def test_decode_finds_a_subpixel_gaussian_peak() -> None:
    y, x = torch.meshgrid(torch.arange(64.0), torch.arange(48.0), indexing="ij")
    hm = torch.exp(-((x - 20.3) ** 2 + (y - 41.7) ** 2) / (2 * 6.0**2))[None, None] * 0.9
    coords, score = model.decode(hm)
    torch.testing.assert_close(coords[0, 0], torch.tensor([20.3, 41.7]), atol=0.05, rtol=0)
    assert abs(score.item() - 0.9) < 0.01


def test_goliath_flip_pairs_swap_left_and_right() -> None:
    names, flip = label_set("goliath-308"), FLIP["goliath-308"]
    assert len(names) == len(flip) == 308
    assert sorted(flip) == list(range(308))

    def side(name: str) -> str:
        words = set(name.split("_"))
        return "l" if words & {"left", "l"} else "r" if words & {"right", "r"} else ""

    for i, j in enumerate(flip):
        assert flip[j] == i
        assert {side(names[i]), side(names[j])} in ({""}, {"l", "r"}), (names[i], names[j])
    assert all(0 <= a < 308 and 0 <= b < 308 for a, b in SKELETONS["goliath-308"])
