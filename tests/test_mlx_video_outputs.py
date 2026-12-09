"""The `video` methods of MLX models return the container a call does (`fastforks.set_outputs`)."""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

import numpy as np
import pytest
import torch

import fastforks
from fastforks import depth, features, promptable_segmentation

pytestmark = [
    pytest.mark.mlx,
    pytest.mark.slow,
    pytest.mark.skipif(
        sys.platform != "darwin" or importlib.util.find_spec("mlx") is None, reason="needs Apple silicon and mlx"
    ),
]

FRAMES = np.random.default_rng(0).integers(0, 255, (4, 128, 160, 3), dtype=np.uint8)


@pytest.mark.parametrize(
    ("task", "name", "kwargs", "field"),
    [
        (depth, "video-depth-anything-s", {}, "inverse_depth"),
        (features, "vjepa2-vitl-fpc64-256", {}, "last_hidden_state"),
        (promptable_segmentation, "sam2.1-hiera-tiny", {"input_boxes": [20, 20, 100, 100]}, "masks"),
    ],
)
def test_video_outputs_follow_set_outputs(task: Any, name: str, kwargs: dict[str, Any], field: str):
    m = task.load(name, device="mlx")
    got = getattr(m.video(FRAMES, **kwargs), field)
    assert isinstance(got, torch.Tensor)
    fastforks.set_outputs("numpy")
    try:
        as_numpy = getattr(m.video(FRAMES, **kwargs), field)
    finally:
        fastforks.set_outputs(None)
    assert isinstance(as_numpy, np.ndarray)
    np.testing.assert_array_equal(as_numpy, got.numpy())
