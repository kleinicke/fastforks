"""Depth Anything 3 on several views: camera conventions, and one view against the depth family."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from fastforks import WeightsError, depth, multiview
from fastforks._core import registry
from fastforks.multiview.models.depth_anything_3_multiview import model as da3
from synth import scene


def test_cameras_are_in_the_frame_of_the_first_view() -> None:
    """Quaternions of any length (x, y, z, w), the fov at the input size, translations turned into view 0's axes."""
    half = math.radians(90) / 2
    turn = [0.0, 0.0, math.sin(half), math.cos(half)]  # 90 degrees about z
    pose = torch.tensor(
        [
            [1.0, 0.0, 0.0, *turn, math.radians(60), math.radians(90)],
            [1.0, 2.0, 0.0, *(3 * v for v in turn), math.radians(60), math.radians(90)],
        ]
    )
    maps = {"depth": torch.ones(2, 4, 6), "conf": torch.full((2, 4, 6), 2.0)}
    out = da3.outputs(maps, pose, (40, 60))
    want = torch.eye(4).repeat(2, 1, 1)
    want[1, 0, 3] = 2.0  # +2 along the world's y is +x of a camera turned by 90 degrees
    torch.testing.assert_close(out["cam_to_world"], want, rtol=0, atol=1e-6)
    k = out["intrinsics"][0]
    assert k[0, 0].item() == pytest.approx(30.0, rel=1e-5)
    assert k[1, 1].item() == pytest.approx(20 / math.tan(math.radians(30)), rel=1e-5)
    assert (k[0, 2].item(), k[1, 2].item()) == (29.5, 19.5)
    assert out["depth"].shape == (2, 40, 60)


def test_heads_decode_views_in_parts() -> None:
    seen = []

    def head(feats: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        seen.append(len(feats[0]))
        return {"depth": feats[0]}

    runner = object.__new__(da3.Portable)
    x = torch.arange(10.0)[:, None]
    assert torch.equal(runner.decode(head, [x, x])["depth"], x)
    assert seen == [4, 4, 2]


@pytest.mark.slow
@pytest.mark.model
def test_one_view_matches_the_depth_family() -> None:
    card, variant = registry.resolve("multiview", "da3-small-multiview")
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"weights not available locally: {e}")
    image = scene()["images"][:1]
    many = multiview.load("da3-small-multiview", device="cpu", long_side=252)(image)
    one = depth.load("da3-small", device="cpu", long_side=252)(image[0])
    np.testing.assert_allclose(many.depth[0].numpy(), one.depth.numpy(), rtol=1e-6)
    np.testing.assert_allclose(many.intrinsics[0].numpy(), one.intrinsics.numpy(), rtol=1e-6)
