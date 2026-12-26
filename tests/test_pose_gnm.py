"""Weight-free checks of the GNM Prediction port: label set, crops, camera features, default camera."""

from __future__ import annotations

import math

import pytest
import torch

from fastforks._core import registry
from fastforks._core.labels import label_set
from fastforks.pose._api import SKELETONS
from fastforks.pose.models.gnm_head.model import _rotations, default_camera
from fastforks.pose.models.gnm_landmarks.crop import crop, regions
from fastforks.pose.models.gnm_landmarks.model import _inside
from fastforks.pose.models.gnm_landmarks.net import camera_features


@pytest.mark.parametrize("name", ["gnm-landmarks-s", "gnm-landmarks-l", "gnm-head"])
def test_cards_share_the_label_set(name: str):
    card, variant = registry.resolve("pose", name)
    assert variant.output_info["label_set"] == "gnm-729"
    assert card.variant_licence(variant).weights_licence == "Apache-2.0"
    assert len(label_set("gnm-729")) == 729
    assert "gnm-729" in SKELETONS


def test_regions_are_squares_around_the_box():
    centre, size = regions(torch.tensor([[10.0, 20.0, 50.0, 120.0]]))
    assert centre.tolist() == [[30.0, 70.0]]
    assert size[0].tolist() == pytest.approx([120.0, 120.0])  # 1.2 times the longer side


@pytest.mark.parametrize("replicate", [False, True])
def test_a_crop_of_the_output_size_copies_the_pixels(*, replicate: bool):
    """Side 8 of a box of 8 pixels: no resampling; outside the image black, or the edge pixel."""
    img = torch.randint(128, 256, (1, 3, 20, 20)) / 255  # the crop is rounded to 8 bits
    size = torch.tensor([[8.0, 8.0]])
    got = crop(img, torch.tensor([[10.0, 9.0]]), size, 8, replicate=replicate)
    torch.testing.assert_close(got, img[:, :, 5:13, 6:14], atol=1e-5, rtol=0)
    left = crop(img, torch.tensor([[-20.0, 10.0]]), size, 8, replicate=replicate)
    assert left.min() >= 0.5 if replicate else left.abs().max() == 0


def test_default_camera_sees_60_degrees_over_the_diagonal():
    k = default_camera(300, 400, torch.device("cpu"))
    assert 2 * math.degrees(math.atan(250 / k[0, 0].item())) == pytest.approx(60)
    assert k[:2, 2].tolist() == [200, 150]


def test_camera_features_of_a_centred_crop():
    """The principal point in the middle: sin 0 and cos 0 for x and y; 48 numbers per face."""
    f = camera_features(default_camera(252, 252, torch.device("cpu"))[None], 252)
    waves = f.reshape(8, 3, 2)  # frequencies, (x, y, size), (sin, cos)
    torch.testing.assert_close(waves[:, :2, 0], torch.zeros(8, 2))
    torch.testing.assert_close(waves[:, :2, 1], torch.ones(8, 2))
    size = 2 * math.tan(math.radians(30)) / math.sqrt(2)  # crop side / focal length
    assert waves[0, 2].tolist() == pytest.approx([math.sin(size), math.cos(size)], abs=1e-5)


def test_soft_clamp_continues_outside_the_crop():
    x = torch.tensor([0.5, 1.0, 1.5, -1.5])
    assert _inside(x).tolist() == pytest.approx([0.5, 1.0, 2.0, -2.0])


def test_rotations_are_orthonormal():
    r = _rotations(torch.randn(3, 24, generator=torch.Generator().manual_seed(0)))
    torch.testing.assert_close(r @ r.mT, torch.eye(3).expand_as(r), atol=1e-5, rtol=0)
    torch.testing.assert_close(torch.linalg.det(r), torch.ones(3, 4))
