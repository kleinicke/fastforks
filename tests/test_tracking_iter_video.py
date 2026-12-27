"""`TrackingModel.iter_video`: the call's tracks frame by frame, also with other calls between two frames."""

from types import SimpleNamespace

import pytest
import torch

from fastforks import tracking
from fastforks._core.errors import InputError
from fastforks.tracking._api import TrackingModel, synthetic_video

LIVE = ["tapnext", "tapnext-pp", "track-on2"]


def test_a_model_that_needs_the_whole_clip_says_so() -> None:
    model = object.__new__(TrackingModel)
    model.__dict__.update(
        _runner=SimpleNamespace(streams_video=False),
        variant=SimpleNamespace(ref="x@1"),
        backend=SimpleNamespace(mode="kernels"),
    )
    with pytest.raises(InputError, match="whole video"):
        model.iter_video(iter([]), [[0, 1, 1]])


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.slow
@pytest.mark.parametrize("mode", ["portable", "kernels"])
@pytest.mark.parametrize("ref", LIVE)
def test_live_tracks_are_the_calls_tracks(ref: str, mode: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    model = tracking.load(ref, mode=mode, device="cuda")
    video = synthetic_video(20, 240, 320, torch.device("cuda"))
    queries = [[0, 60.0, 50.0], [6, 200.0, 120.0], [6, 100.0, 180.0]]
    want = model(video, queries)
    other = video.flip(-1)

    live = model.iter_video(iter(video), queries)
    second = model.iter_video(iter(other), queries)  # the same sizes: it needs the same graph buffers
    tracks, visibility = [], []
    for t, r in enumerate(live):
        tracks.append(r.tracks)
        visibility.append(r.visibility)
        if t in {3, 4, 11}:
            next(second)
        if t == 8:
            model(other, queries)
        if t == 14:
            model.release_graphs()
    assert len(tracks) == len(video)
    started = torch.arange(len(video), device="cuda")[:, None] >= torch.tensor([0, 6, 6], device="cuda")
    error = (torch.stack(tracks) - want.tracks).abs().amax(-1)[started]
    assert float(error.max()) < 0.25  # px; float16 rounding of another batch size or attention length
    assert torch.equal(torch.stack(visibility)[started] > 0.5, want.visible[started])


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.slow
def test_a_live_video_without_frames_is_refused() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    model = tracking.load("tapnext", mode="portable", device="cuda")
    with pytest.raises(InputError, match="no frames"):
        model.iter_video(iter([]), [[0, 1, 1]])
