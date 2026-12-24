"""`fastforks.tracking._clip`: reading the frames of a clip and splitting its queries."""

from __future__ import annotations

import weakref

import pytest
import torch
import torch.nn.functional as F

from fastforks.tracking._clip import queries_per_pass, read_frames


@pytest.mark.parametrize(("height", "width"), [(90, 130), (32, 40), (20, 30)])
@pytest.mark.parametrize("mode", [{}, {"antialias": True}, {"align_corners": True}])
def test_read_frames_as_one_batch(height: int, width: int, mode: dict[str, bool]) -> None:
    video = torch.rand(5, 3, height, width)
    batch = video[1:4]
    if (height, width) != (32, 40):
        batch = F.interpolate(batch, (32, 40), mode="bilinear", **{"align_corners": False, **mode})
    assert torch.equal(read_frames(lambda t: video[t : t + 1], range(1, 4), (32, 40), **mode), batch)


def test_large_frames_are_held_one_at_a_time() -> None:
    held: list[weakref.ref[torch.Tensor]] = []

    def frame(t: int) -> torch.Tensor:
        assert sum(ref() is not None for ref in held) <= 1  # the caller's last one
        x = torch.full((1, 3, 64, 64), float(t))
        held.append(weakref.ref(x))
        return x

    assert read_frames(frame, range(6), (16, 16)).shape == (6, 3, 16, 16)


def test_queries_per_pass() -> None:
    assert [queries_per_pass(n) for n in (1, 24, 48, 96, 1000)] == [256, 256, 128, 64, 16]
