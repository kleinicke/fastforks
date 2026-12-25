"""Scenes of photos of different sizes: pixel coordinates, principal point and mask of the results (fake network)."""

from __future__ import annotations

import json
import types
from typing import Any

import numpy as np
import pytest
import torch

from fastforks import InputError, multiview
from fastforks._core import registry
from fastforks.multiview._runner import Runner
from fastforks.multiview.models.vggt.params import Params

pytestmark = pytest.mark.usefixtures("card_min_size")

F = 50.0


class Fake(Runner):
    """Depth = the red channel + 1; the principal point is the centre of the view, as the networks place it."""

    mixed_sizes = True

    Params = Params

    def __call__(self, images, *_: Any, **__: Any):
        n, _c, h, w = images.shape
        k = torch.tensor([[F, 0, (w - 1) / 2], [0, F, (h - 1) / 2], [0, 0, 1]]).repeat(n, 1, 1)
        depth = images[:, 0].float() + 1
        return {
            "depth": depth,
            "world_points": depth[..., None].repeat(1, 1, 1, 3),
            "intrinsics": k,
            "cam_to_world": torch.eye(4).repeat(n, 1, 1),
        }


class OneSize(Fake):
    mixed_sizes = False


class WithCameras(Fake):
    intrinsics = "optional"


def _load(monkeypatch, runner=Fake):
    monkeypatch.setattr(registry, "import_model", lambda _card: types.SimpleNamespace(RUNNERS={"portable": runner}))
    return multiview.load("vggt-1b", device="cpu", mode="portable")


def _photo(h, w):
    """Smooth ramps, so that a photo scaled to the canvas and back keeps its values (away from the border)."""
    y, x = np.mgrid[:h, :w]
    return np.stack([(x + 2 * y) / 400, x / 200, y / 200], -1).astype(np.float32)


def test_maps_have_the_photos_pixels(monkeypatch, tmp_path):
    """A landscape, an upright and a small photo: every map, `intrinsics` and `mask` refer to the photo's own pixels."""
    model = _load(monkeypatch)
    photos = [_photo(60, 80), _photo(80, 60), _photo(30, 40)]
    result = model(photos)
    assert result.depth.shape == (3, 80, 80)
    factor = [1, 1, 2]  # the small photo is seen at twice its size
    for i, photo in enumerate(photos):
        h, w = photo.shape[:2]
        b = 0 if factor[i] == 1 else 2
        want = torch.from_numpy(photo[..., 0]) + 1
        got = result.depth[i, :h, :w]
        torch.testing.assert_close(got[b : h - b, b : w - b], want[b : h - b, b : w - b], atol=2e-3, rtol=0)
        assert result.mask[i, :h, :w].all()
        assert result.mask[i].sum() == h * w
        assert not result.depth[i][~result.mask[i]].any()
        k = [[F / factor[i], 0, (w - 1) / 2], [0, F / factor[i], (h - 1) / 2], [0, 0, 1]]
        torch.testing.assert_close(result.intrinsics[i], torch.tensor(k), atol=1e-4, rtol=0)
    result.cpu().save_scene(tmp_path, "nerfstudio")
    frames = json.loads((tmp_path / "transforms.json").read_text())["frames"]
    assert [(f["h"], f["w"]) for f in frames] == [(60, 80), (80, 60), (30, 40)]
    result.save(tmp_path / "depth.npy", view=1)
    assert np.load(tmp_path / "depth.npy").shape == (80, 60)


def test_8bit_photos_stay_8bit_in_the_colours(monkeypatch):
    photos = [(255 * _photo(*size)).astype(np.uint8) for size in ((60, 80), (80, 60))]
    result = _load(monkeypatch)(photos)
    want = torch.from_numpy(photos[1][..., 0]).float() / 255 + 1
    torch.testing.assert_close(result.depth[1, :80, :60], want, atol=1e-5, rtol=0)


def test_one_size_is_unchanged(monkeypatch):
    result = _load(monkeypatch)([_photo(60, 80)] * 2)
    assert result.mask is None
    assert result.depth.shape == (2, 60, 80)


def test_other_models_keep_the_error(monkeypatch):
    photos = [_photo(60, 80), _photo(80, 60)]
    with pytest.raises(InputError, match="one size"):
        _load(monkeypatch, OneSize)(photos)
    model, k = _load(monkeypatch, WithCameras), np.eye(3, dtype=np.float32)
    assert model(photos).depth.shape == (2, 80, 80)
    with pytest.raises(InputError, match="one size"):  # the given intrinsics would need moving too
        model(photos, intrinsics=k)


@pytest.mark.parametrize(
    ("ref", "allowed"),
    [
        *((ref, True) for ref in ("vggt-1b", "vggt-omega-1b-512", "pi3", "pi3x", "loopmap", "mapanything-apache")),
        *((ref, False) for ref in ("lingbot-map", "anysplat", "mvsanywhere")),
    ],
)
def test_models_that_take_mixed_sizes(ref, allowed):
    card, _ = registry.resolve("multiview", ref)
    runners = registry.import_model(card).RUNNERS
    assert {r.mixed_sizes for name, r in runners.items() if name in {"portable", "kernels"}} == {allowed}
