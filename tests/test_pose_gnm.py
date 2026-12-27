"""Weight-free checks of the GNM Prediction port: label set, crops, camera features, default camera."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from fastforks._core import registry
from fastforks._core.labels import label_set
from fastforks.pose import _render
from fastforks.pose._api import SKELETONS, PoseMeshResult
from fastforks.pose.models.gnm_head.model import _rotations, default_camera
from fastforks.pose.models.gnm_landmarks.crop import crop, regions
from fastforks.pose.models.gnm_landmarks.model import Portable, _inside
from fastforks.pose.models.gnm_landmarks.net import camera_features


@pytest.mark.parametrize("name", ["gnm-landmarks-s", "gnm-landmarks-l", "gnm-head"])
def test_cards_share_the_label_set(name: str):
    card, variant = registry.resolve("pose", name)
    assert variant.output_info["label_set"] == "gnm-729"
    assert card.variant_licence(variant).weights_licence == "Apache-2.0"
    assert len(label_set("gnm-729")) == 729
    assert len(SKELETONS["gnm-729"]) == 637
    assert max(map(max, SKELETONS["gnm-729"])) < 729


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
    torch.testing.assert_close(
        crop((img * 255).round().byte(), torch.tensor([[10.0, 9.0]]), size, 8, replicate=replicate), got
    )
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


def _finder(face: tuple[float, float, float, float]) -> SimpleNamespace:
    """A landmark model that sees the box `face` a little better the closer it looks."""
    seen: list[float] = []

    def people(_crops: torch.Tensor, _centre: torch.Tensor, size: torch.Tensor) -> dict[str, torch.Tensor]:
        seen.append(size[0, 0].item())
        off = size[0, 0] * 0.02
        x0, y0, x1, y1 = face
        return {"keypoints": torch.tensor([[[x0, y0], [x1, y1], [math.nan, 0]]]) + off}

    return SimpleNamespace(people=people, crops=lambda *_a: None, seen=seen)


def test_locate_looks_closer_until_the_box_settles():
    net = _finder((30.0, 40.0, 70.0, 90.0))
    box = Portable.locate(net, torch.zeros(1, 3, 100, 200))  # ty: ignore[invalid-argument-type] - a stub
    assert net.seen[0] == 200  # the whole image, no margin
    assert net.seen[1:] == pytest.approx([60.0, 60.0])  # 1.2 times the longer side
    assert box[0].tolist() == pytest.approx([31.2, 41.2, 71.2, 91.2])
    nothing = _finder((300.0, 40.0, 370.0, 90.0))
    assert Portable.locate(nothing, torch.zeros(1, 3, 100, 200)).shape == (0, 4)  # ty: ignore[invalid-argument-type]


def _cube() -> tuple[torch.Tensor, torch.Tensor]:
    """A cube of side 1 around the origin, its triangles counter-clockwise from outside."""
    v = torch.tensor([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return v, torch.tensor([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


@pytest.mark.parametrize("flip", [False, True])
def test_render_draws_the_near_side_where_the_camera_sees_it(*, flip: bool):
    """The front face of a cube 3 m away covers focal / 2.5 pixels; either winding; nothing elsewhere."""
    v, f = _cube()
    photo = torch.full((3, 60, 80), 0.25)
    one = {"scores": torch.ones(1), "boxes": torch.zeros(1, 4), "keypoints": torch.zeros(1, 1, 2)}
    r = PoseMeshResult(
        **one,
        keypoint_scores=torch.ones(1, 1),
        keypoint_names=("a",),
        skeleton=(),
        model="m",
        backend=None,  # ty: ignore[invalid-argument-type]
        keypoints_3d=torch.zeros(1, 1, 3),
        translation=torch.tensor([[0.0, 0.0, 3.0]]),
        focal=torch.tensor([50.0]),
        vertices=v[None],
        faces=f.flip(1) if flip else f,
    )
    out = r.render(photo)
    drawn = (out - photo).abs().amax(0) > 0.05
    assert drawn.sum().item() == 21 * 21  # the edges cross the outer pixels' centres
    assert drawn[20:41, 30:51].all()
    assert torch.equal(r[:0].render(photo), photo)
    camera = [[50.0, 0, 20.0], [0, 50.0, 30.0], [0, 0, 1]]
    assert ((r.render(photo, camera) - photo).abs().amax(0) > 0.05)[20:40, 10:30].all()


def test_render_lines_and_colours():
    """A red cube with black lines 1 cm wide along the edges of its sides, not along their diagonals."""
    v, f = _cube()
    edge = v[f.roll(-1, 1)] - v[f.roll(1, 1)]
    look = _render.MeshLook(f, torch.tensor([[1.0, 0, 0]]).expand(8, 3), (edge.norm(dim=2) < 1.1) * 0.05)
    camera = torch.tensor([[100.0, 0, 40], [0, 100.0, 40], [0, 0, 1]])
    out = _render.draw(torch.ones(3, 80, 80), (v + torch.tensor([0, 0, 3.0]))[None], f, camera, look)
    assert out[1:, 40, 40].max() == 0
    assert out[0, 40, 40] > 0.3
    assert out[0, 40, 21] < 1e-6  # the left edge: 5 cm are 2 pixels
    assert out[:, 5, 5].tolist() == [1, 1, 1]


@pytest.mark.mps
def test_render_on_mps_matches_the_cpu():
    """MPS has no float64: the mesh is drawn on the host, the picture comes back on the device."""
    if not torch.backends.mps.is_available():
        pytest.skip("no MPS")
    v, f = _cube()
    look = _render.MeshLook(f, torch.ones(8, 3), torch.zeros(len(f), 3))
    camera = torch.tensor([[100.0, 0, 40], [0, 100.0, 40], [0, 0, 1]])
    args = (torch.zeros(3, 80, 80), (v + torch.tensor([0, 0, 3.0]))[None], f, camera)
    out = _render.draw(*(a.to("mps") for a in args), look.to("mps"))
    assert out.device.type == "mps"
    torch.testing.assert_close(out.cpu(), _render.draw(*args, look))
