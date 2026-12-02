"""The guard against "shorter side to N" resizes that blow a thin image up (`fastforks._core.netsize`)."""

from __future__ import annotations

import pytest

from fastforks._core.errors import InputError
from fastforks._core.netsize import check_network_size
from fastforks.depth.models.any2full.params import network_size as any2full_size
from fastforks.depth.models.video_depth_anything.params import network_size as video_size
from fastforks.depth.models.zipdepth.params import network_size as zipdepth_size
from fastforks.edges._runner import detect_size
from fastforks.shared.seg_size import target_size as seg_size


@pytest.mark.parametrize(
    "resize",
    [
        lambda h, w: any2full_size(h, w, 518),
        lambda h, w: zipdepth_size(h, w, 384),
        lambda h, w: detect_size(h, w, 512),
        lambda h, w: seg_size(h, w, ("eomt", 640)),
    ],
)
def test_a_thin_strip_is_an_input_error(resize):
    with pytest.raises(InputError, match="crop or pad"):
        resize(8, 4000)
    resize(1080, 1920)


def test_video_depth_frames_beyond_the_ratio_cap_are_an_input_error():
    with pytest.raises(InputError, match="too thin"):
        video_size(8, 4000, 518)


def test_a_large_image_that_is_not_scaled_up_passes():
    assert check_network_size(8000, 8000, 8008, 8008) == (8008, 8008)


def test_mmseg_rule_of_a_thin_image_is_refused() -> None:
    with pytest.raises(InputError, match="thin"):
        seg_size(16, 2000, ("mmseg", 99999999, 512))
    assert seg_size(480, 640, ("mmseg", 99999999, 512)) == (512, 683)
