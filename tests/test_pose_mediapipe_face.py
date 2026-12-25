"""Weight-free checks of the MediaPipe Face Landmarker port: card, label set, anchors, ROI geometry, tflite reader."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fastforks._core import registry
from fastforks._core.labels import label_set
from fastforks.pose._api import SKELETONS
from fastforks.pose.models.mediapipe_face import blaze, host
from fastforks.shared import tflite


def test_card_and_label_set():
    card, variant = registry.resolve("pose", "mediapipe-face-landmarker")
    assert card.variant_licence(variant).weights_licence == "Apache-2.0"
    assert variant.weights[0].name == "face_landmarker.task"
    assert len(variant.weights[0].sha256) == 64
    assert len(label_set("face-478")) == 478
    assert "face-478" in SKELETONS


def test_anchor_count_and_range():
    a = host.anchor_centres(128)
    assert a.shape == (896, 2)  # 16 * 16 * 2 + 8 * 8 * 6 anchors
    assert a.min() > 0
    assert a.max() < 1


def test_normalize_radians_wraps():
    a = np.array([0.0, 3 * math.pi, -3 * math.pi / 2, math.pi / 2])
    got = host.normalize_radians(a)
    assert got.min() >= -math.pi - 1e-5
    assert got.max() <= math.pi + 1e-5
    np.testing.assert_allclose(np.cos(got), np.cos(a), atol=1e-12)


def test_warp_project_roundtrip():
    """A rotated crop of a gradient image, projected back, hits the crop's pixel positions in the source."""
    h, w = 80, 120
    ys, xs = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    img = torch.stack([xs, ys, xs * 0])[None]
    centre, side, rot = torch.tensor([[60.0, 40.0]]), torch.tensor([40.0]), torch.tensor([0.4])
    out = 32
    crop = blaze.warp(img, centre, side, rot, out)
    lm = torch.stack(torch.meshgrid(torch.arange(out).float(), torch.arange(out).float(), indexing="xy"), -1)
    lm = torch.cat([lm.reshape(1, -1, 2), torch.zeros(1, out * out, 1)], -1)
    pts = torch.from_numpy(host.project(*(t.numpy() for t in (lm, centre, side, rot)), out)).reshape(out, out, 2)
    torch.testing.assert_close(crop[0, 0], pts[..., 0], atol=1e-3, rtol=0)
    torch.testing.assert_close(crop[0, 1], pts[..., 1], atol=1e-3, rtol=0)


def test_crops_replicate_the_edge():
    """Landmark crops outside the image take the nearest edge pixel (the graphs' BORDER_REPLICATE), not zero."""
    img = torch.full((1, 3, 20, 20), 0.5)
    crop = blaze.warp(img, torch.tensor([[0.0, 0.0]]), torch.tensor([20.0]), torch.zeros(1), 8)
    torch.testing.assert_close(crop, torch.full_like(crop, 0.5))


def test_letterbox_pads_the_short_side():
    img = torch.ones(1, 3, 40, 100)
    box = blaze.letterbox(img, 50)
    assert box.shape == (1, 3, 50, 50)
    assert box[0, :, 0].abs().max() == 0  # top rows are padding
    assert box[0, :, 25, 25].min() == pytest.approx(1.0, abs=1e-4)


def test_detections_are_the_weighted_mean_of_overlapping_boxes():
    """Anchors 3 and 5 (one face) and 700 (another) pass the threshold; the best one comes first."""
    anchors = host.anchor_centres(128)
    reg, cls = np.zeros((896, 16), np.float16), np.full((896, 1), -9.0, np.float16)
    boxes = {3: (0.30, 1.0), 5: (0.32, 2.0), 700: (0.70, 3.0)}  # centre (x = y), logit
    for i, (at, logit) in boxes.items():
        reg[i, :2], reg[i, 2:4], cls[i] = (at - anchors[i]) * 128, 0.2 * 128, logit
        reg[i, 4:] = np.tile((at - anchors[i]) * 128, 6)
    score, box, kp = host.weighted_nms(*host.decode(reg, cls, anchors, 128, 6, 0.5), 0.3)
    p = {i: 1 / (1 + math.exp(-logit)) for i, (_, logit) in boxes.items()}
    np.testing.assert_allclose(score, [p[700], p[5]], rtol=1e-6)
    at = np.array([0.70, (0.30 * p[3] + 0.32 * p[5]) / (p[3] + p[5])])
    np.testing.assert_allclose(box, at[:, None] + np.array([-0.1, -0.1, 0.1, 0.1]), atol=1e-3)
    np.testing.assert_allclose(kp, np.broadcast_to(at[:, None, None], (2, 6, 2)), atol=1e-3)
    score, box, kp = host.weighted_nms(*host.decode(reg, cls, anchors, 128, 6, 0.99), 0.3)
    assert (score.shape, box.shape, kp.shape) == ((0,), (0, 4), (0, 6, 2))


def test_rois_upright_face():
    """Eyes level: no rotation; the box is scaled by `scale` on its long side."""
    box = np.array([[0.4, 0.4, 0.6, 0.6]], np.float32)
    kp = np.array([[[0.45, 0.45], [0.55, 0.45]]], np.float32)
    c, s, r = host.rois(box, kp, (100, 100), start=0, end=1, target=0.0, scale=1.5, shift_y=0.0)
    np.testing.assert_allclose(r, [0], atol=1e-6)
    np.testing.assert_allclose(c, [[50, 50]], rtol=1e-5)
    np.testing.assert_allclose(s, [30], rtol=1e-5)


def test_crops_are_read_in_batches():
    """11 crops: 8, then 3; every row belongs to its own crop."""
    seen = []

    def landmarks(crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seen.append(len(crops))
        return crops[:, :, :1, 0].transpose(1, 2), crops[:, 0, 0, 0]

    crops = torch.arange(11.0)[:, None, None, None].expand(-1, 3, 4, 4)
    lm, presence = blaze.Landmarker._batches(SimpleNamespace(landmarks=landmarks), crops)
    assert seen == [8, 3]
    assert presence.tolist() == list(range(11))
    assert lm[:, 0, 0].tolist() == list(range(11))


def test_tflite_reader_rejects_garbage():
    with pytest.raises(Exception):  # noqa: B017, PT011 - any parse error
        tflite.parse(b"not a flatbuffer at all, definitely not")
