"""Sapiens2 pose pieces without weights (CPU): the head names, the UDP crop, DARK-UDP decoding, the flip pairs."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fastforks._core.labels import label_set
from fastforks.pose._api import SKELETONS
from fastforks.pose.models.sapiens2_pose import model
from fastforks.pose.models.sapiens2_pose.net import Sapiens2Pose
from fastforks.segmentation.models.sapiens2.params import Arch
from fastforks.shared.topdown import FLIP, host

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


@pytest.mark.mlx
def test_mlx_crop_and_decode_match_numpy() -> None:
    """The MLX runner's GPU crop gathers and heatmap blur against the NumPy reference (shrunk and enlarged boxes)."""
    mx = pytest.importorskip("mlx.core")
    from fastforks.pose.models.sapiens2_pose import mlx  # noqa: PLC0415 - MLX only

    rng = np.random.default_rng(0)
    image = rng.random((1, 3, 40, 50), np.float32)
    centre, size = host.crop_boxes(np.array([[2, 3, 20, 30], [-9, -9, 90, 80]], np.float32), 32, 24)
    want = host.udp_crop(image, centre, size, 32, 24)
    np.testing.assert_array_equal(host.udp_crop_mlx(image, centre, size, 32, 24), want)
    hm = (rng.integers(0, 16, (2, 5, 20, 16)) / 16).astype(np.float32)  # ties: the first maximum
    coords, score = mlx.decode(hm)
    got, got_score = mlx.decode_mlx(mx.array(hm.transpose(0, 2, 3, 1)))
    np.testing.assert_array_equal(got_score, score)
    np.testing.assert_allclose(got, coords, atol=0.01)


@pytest.mark.mlx
def test_mlx_crops_of_uint8_images_equal_the_float_ones() -> None:
    """`Runner.uint8_input` of the MLX top-down runners: the three crop kernels give the same bits from the levels."""
    pytest.importorskip("mlx.core")
    from fastforks.pose.models.vitpose.mlx import unbiased_crop_mlx  # noqa: PLC0415 - MLX only

    levels = np.random.default_rng(1).integers(0, 256, (1, 3, 40, 50)).astype(np.uint8)
    levels[0, :, 0, :] = np.arange(150).reshape(3, 50) + 106  # every level occurs
    image = levels.astype(np.float32) / np.float32(255)
    centre, size = host.crop_boxes(np.array([[2, 3, 20, 30], [-9, -9, 90, 80]], np.float32), 32, 24)
    for crop in (host.crop_mlx, host.udp_crop_mlx, lambda *a: np.array(unbiased_crop_mlx(*a))):
        np.testing.assert_array_equal(crop(levels, centre, size, 32, 24), crop(image, centre, size, 32, 24))


@pytest.mark.gpu
def test_kernel_crop_and_decode_match_portable() -> None:
    """`pose_heatmap.udp_gather` is bit-identical to the tap loop; `heatmap_decode` (fp16 channels-last and strided
    float32 maps, ties, edge maxima) matches `decode`."""
    from fastforks.kernels import pose_heatmap  # noqa: PLC0415 - CUDA only

    lib, dev = pose_heatmap.load(torch.device("cuda")), "cuda"
    torch.manual_seed(0)
    image = torch.rand(1, 3, 97, 131, device=dev)
    boxes = torch.tensor([[2.0, 3.0, 20.0, 30.0], [-9.0, -9.0, 140.0, 110.0], [40.0, 10.0, 90.0, 95.0]], device=dev)
    centre, size = model.crop_boxes(boxes, 64, 48)
    want = model.udp_crop(image, centre, size, 64, 48)
    got = model.udp_crop(image, centre, size, 64, 48, gather=lambda *a: pose_heatmap.udp_gather(lib, *a))
    torch.testing.assert_close(got, want, atol=0, rtol=0)

    g = torch.tensor(model._gauss(), device=dev)
    hm = (torch.randint(0, 16, (3, 10, 40, 36), device=dev) / 16).half()  # ties: the first maximum
    hm[0, 0] = 0
    hm[0, 0, 0, 0] = 1  # maxima at the corners
    hm[0, 1, 39, 35] = 2
    for maps in (hm.contiguous(memory_format=torch.channels_last), hm.float().transpose(2, 3).contiguous().mT):
        coords, score = model.decode(maps.float().contiguous())
        s, idx, peak, near = pose_heatmap.heatmap_decode(lib, maps, g)
        torch.testing.assert_close(s, score, atol=0, rtol=0)
        got_coords, _ = model.refine(near, peak, s, idx % 36, idx // 36)
        torch.testing.assert_close(got_coords, coords, atol=1e-4, rtol=0)
