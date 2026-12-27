"""Aligned face crops (`pose.align_faces`) and `restoration.restore_faces`, without weights."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import fastforks
from fastforks import pose, restoration
from fastforks._core.errors import InputError
from fastforks.pose import faces
from fastforks.restoration.faces import paste

FFHQ = torch.tensor(faces._TEMPLATES["ffhq"][1])


def _photo(h: int = 320, w: int = 400) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    return torch.stack([xs, ys, (xs + ys) / 2])  # smooth: resampling it twice keeps it


def _landmarks(template: torch.Tensor, side: int) -> torch.Tensor:
    """A turned face of 40 % of the crop's size whose crop lies inside the photo."""
    a, scale = 0.3, 2.5 * side / 512
    rot = scale * torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (template - side / 2) @ torch.linalg.inv(rot).T + torch.tensor([200.0, 160.0])


def test_alignment_maths() -> None:
    """The similarity fit recovers a transform; warp and its inverse round-trip; an unchanged face pastes back as is."""
    image, points = _photo(), _landmarks(FFHQ, 512)
    m = faces.similarity(points, FFHQ)
    torch.testing.assert_close((points.double() @ m[:, :2].T + m[:, 2]).float(), FFHQ, atol=1e-3, rtol=0)
    crop, t = faces.crop(image, points, "ffhq")
    assert crop.shape == (3, 512, 512)
    back = paste(image, crop, t)
    assert back.shape == image.shape
    assert (back - image).abs().max() < 0.01  # the crop is the image resampled
    shifted = faces.warp(image, torch.tensor([[1.0, 0, 2], [0, 1, 0]]), (320, 400))
    torch.testing.assert_close(shifted[:, :, 2:], image[:, :, :-2])


def test_align_faces_puts_the_landmarks_at_the_template() -> None:
    """The crop shows at each template point what the photo shows at the landmark; shapes, containers and errors."""
    image = _photo()
    target = torch.tensor(faces._TEMPLATES["arcface"][1])
    points = _landmarks(target, 112)
    crops = pose.align_faces(image, torch.stack([points, points + 5]))
    assert crops.shape == (2, 3, 112, 112)
    for (x, y), (u, v) in zip(points.round().long().tolist(), target.round().long().tolist(), strict=True):
        assert (crops[0, :, v, u] - image[:, y, x]).abs().max() < 0.02
    assert pose.align_faces(image, points.numpy()).shape == (3, 112, 112)
    assert pose.align_faces(image, points[None][:0]).shape == (0, 3, 112, 112)
    outside = pose.align_faces(torch.ones(3, 40, 40), points)
    assert outside[:, 0, 0].tolist() == [0, 0, 0]
    gray = pose.align_faces(torch.ones(3, 40, 40), _landmarks(FFHQ, 512), "ffhq")
    np.testing.assert_allclose(gray[:, 0, 0], [132 / 255, 133 / 255, 135 / 255], rtol=1e-6)
    fastforks.set_outputs("numpy")
    try:
        assert isinstance(pose.align_faces(image, points), np.ndarray)
    finally:
        fastforks.set_outputs(None)
    with pytest.raises(InputError, match="five"):
        pose.align_faces(image, torch.zeros(1, 17, 2))
    with pytest.raises(InputError, match="template must be one of arcface, ffhq"):
        pose.align_faces(image, points, "lfw")  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="one photo"):
        pose.align_faces(torch.zeros(2, 3, 40, 40), points)


def test_restore_faces() -> None:
    """Each face with a usable eye distance is replaced by the model's output, the rest of the photo stays."""
    points = (FFHQ - 256) * 0.2 + torch.tensor([90.0, 70.0])
    seen: list[tuple[int, ...]] = []

    class Detector:
        device = torch.device("cpu")

        def __call__(self, x: torch.Tensor) -> SimpleNamespace:
            seen.append(tuple(x.shape))
            s = x.shape[-1] / 200  # small photos come scaled up
            return SimpleNamespace(keypoints=torch.stack([points * s, points[:1].expand(5, 2) * s]))

    class White:
        device, backend, options = torch.device("cpu"), "portable", {}
        card, variant = SimpleNamespace(family="gfpgan"), SimpleNamespace(ref="gfpgan-v1.4@1")

        def __call__(self, x: torch.Tensor) -> SimpleNamespace:
            seen.append(tuple(x.shape))
            return SimpleNamespace(image=torch.ones_like(x))

    model: restoration.RestorationModel = White()  # ty: ignore[invalid-assignment]
    find: pose.PoseModel = Detector()  # ty: ignore[invalid-assignment]
    r = restoration.restore_faces(np.zeros((150, 200, 3), np.uint8), model, detector=find)
    assert isinstance(r, restoration.RestorationResult)
    assert seen == [(3, 640, 853), (3, 512, 512)]  # one restored face: the second has no eye distance
    assert r.image.shape == (3, 150, 200)
    assert r.image[:, 70, 90].min() > 0.9
    assert r.image[:, 5, 5].max() == 0
    several = restoration.restore_faces([torch.zeros(3, 150, 200)] * 2, model, detector=find)
    assert [x.image.shape for x in several] == [(3, 150, 200)] * 2
    with pytest.raises(InputError, match="one photo or a list"):
        restoration.restore_faces(torch.zeros(2, 3, 150, 200), model, detector=find)
    model.card = SimpleNamespace(family="realesrgan")  # ty: ignore[invalid-assignment]
    with pytest.raises(InputError, match="face restoration model"):
        restoration.restore_faces(torch.zeros(3, 150, 200), model, detector=find)
