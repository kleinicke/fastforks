"""Weight-free checks of the MediaPipe Hand Landmarker port: card, label set, palm anchors, the graph's ROI angle."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fastforks._core import registry
from fastforks._core.labels import label_set
from fastforks.pose._api import SKELETONS
from fastforks.pose.models.mediapipe_face import host
from fastforks.pose.models.mediapipe_hand.model import Portable


def test_card_and_label_set():
    card, variant = registry.resolve("pose", "mediapipe-hand-landmarker")
    assert card.variant_licence(variant).weights_licence == "Apache-2.0"
    assert variant.weights[0].name == "hand_landmarker.task"
    assert len(variant.weights[0].sha256) == 64
    assert len(label_set("coco-wholebody-hand-21")) == Portable.landmark_points
    assert "coco-wholebody-hand-21" in SKELETONS


def test_palm_anchor_count():
    a = host.anchor_centres(Portable.detector_size)
    assert a.shape == (2016, 2)  # 24 * 24 * 2 + 12 * 12 * 6 anchors


def test_roi_angle_is_90_radians():
    """The Tasks graph's target angle is 90 in the radians field: an upright hand's crop turns by 90 - pi/2, wrapped."""
    box = np.array([[0.4, 0.4, 0.6, 0.6]], np.float32)
    kp = np.zeros((1, 7, 2), np.float32)
    kp[0, 0] = 0.5, 0.6  # wrist
    kp[0, 2] = 0.5, 0.4  # middle finger base, straight above
    _, side, rot = host.rois(box, kp, (100, 100), **Portable.roi)
    want = 90.0 - math.pi / 2
    want -= 2 * math.pi * math.floor((want + math.pi) / (2 * math.pi))
    assert math.degrees(want) == pytest.approx(26.62, abs=0.01)
    np.testing.assert_allclose(rot, [want], atol=1e-5)
    np.testing.assert_allclose(side, [20 * 2.6], rtol=1e-5)
