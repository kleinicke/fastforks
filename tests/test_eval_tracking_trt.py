"""Fixed tracking evaluation uses only annotated prompts after their query frames."""

import numpy as np
import pytest
import torch

import eval_tracking_trt as ev


def test_prompts_repeat_visible_tracks_in_input_pixels() -> None:
    points = np.full((2, 24, 2), 0.5, dtype=np.float32)
    occ = np.ones((2, 24), dtype=bool)
    occ[0, [0, 3, 16]] = False
    occ[1, 22] = False
    queries, first, flags, target = ev.prompts(points, occ)
    np.testing.assert_array_equal(first, [0, 16, 22])
    np.testing.assert_array_equal(queries[:, 0], first)
    np.testing.assert_array_equal(queries[:, 1:], [[426.5, 239.5]] * 3)
    np.testing.assert_array_equal(flags, occ[[0, 0, 1]])
    np.testing.assert_array_equal(target, np.full((3, 24, 2), 128))


def test_fixed_tracking_excludes_filler_and_pre_prompt_frames() -> None:
    first = np.array([0, 16])
    gt = np.full((2, 24, 2), 128, dtype=np.float32)
    flags = np.zeros((2, 24), dtype=bool)
    tracks = torch.tensor([426.5, 239.5]).expand(24, 256, 2)
    a = {"tracks": tracks, "visibility": torch.ones(24, 256)}
    b = {name: x.clone() for name, x in a.items()}
    b["tracks"][:, 2:] = 0
    b["visibility"][:, 2:] = 0
    b["tracks"][:17, 1] = 0
    b["visibility"][:17, 1] = 0
    result = ev.compare(first, flags, gt, a, b)
    assert result["portable"] == result["tensorrt"] == {"aj": 1.0, "delta_avg": 1.0, "oa": 1.0}
    assert (result["after"], result["late"], result["flips"], result["max"]) == (30, 1, 0, 0)
    b["visibility"][17, 1] = 0.5
    b["tracks"][17, 1, 0] += 19
    result = ev.compare(first, flags, gt, a, b)
    assert (result["flips"], result["max"], result["visible_max"]) == (1, 19, 0)
    assert result["tensorrt"]["oa"] == pytest.approx(29 / 30)
    b["tracks"][17, 1, 0] = torch.nan
    with pytest.raises(ValueError, match="non-finite"):
        ev.compare(first, flags, gt, a, b)


def test_missed_by_both_is_still_visible_in_the_annotations() -> None:
    first = np.array([3])
    gt = np.full((1, 24, 2), 128, dtype=np.float32)
    flags = np.zeros((1, 24), dtype=bool)
    flags[0, 5] = True
    a = {"tracks": torch.zeros(24, 256, 2), "visibility": torch.ones(24, 256)}
    a["visibility"][4:6, 0] = 0
    b = {name: x.clone() for name, x in a.items()}
    b["tracks"][4, 0, 0] = 391
    b["tracks"][5, 0, 0] = 501
    result = ev.compare(first, flags, gt, a, b)
    assert (result["visible"], result["visible_max"], result["flips"]) == (18, 0, 0)
    assert (result["labeled_visible"], result["labeled_visible_max"]) == (19, 391)
    assert (result["missed_by_both"], result["missed_by_both_max"], result["max"]) == (1, 391, 501)


def test_staged_window_forwards_carried_state_and_keeps_short_windows_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock  # noqa: PLC0415

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:native")
    from trt_debug.alltracker_window import staged_window  # noqa: PLC0415

    original = Mock()
    engine = Mock()
    anchor, frames = torch.ones(3), torch.zeros(16, 3)
    flow, confidence = torch.ones(16, 2), torch.full((16, 2), 0.5)
    engine.run.return_value = {"mask": 3, "flow": 1, "conf": 2}
    predict = staged_window(original, engine)
    assert predict(anchor, frames, flow, confidence, 4) == (1, 2, 3)
    engine.run.assert_called_once_with(anchor=anchor, features=frames, flow_in=flow, conf_in=confidence)
    original.assert_not_called()
    with pytest.raises(ValueError, match="four iterations"):
        predict(anchor, frames, flow, confidence, 3)
    short = (anchor, frames[:1], flow[:1], confidence[:1], 4)
    assert predict(*short) is original.return_value
    original.assert_called_once_with(*short)
    engine.run.assert_called_once()


def test_staged_track_on_head_pads_only_inactive_points(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock  # noqa: PLC0415

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:native")
    from trt_debug.track_on_head import staged_head  # noqa: PLC0415

    engine = Mock()
    engine.shapes = {"query": (4, 3)}
    frame = Mock(value=torch.ones(1, 7, 3))
    engine.run.return_value = {"offset": torch.ones(4, 2), "visibility": torch.arange(4)}
    predict = staged_head(None, engine)
    query, patch = torch.ones(2, 3), torch.full((2, 2), 5.0)
    offset, visibility = predict(query, frame, patch)
    inputs = engine.run.call_args.kwargs
    assert inputs["value"] is frame.value
    for name, original in (("query", query), ("patch", patch)):
        torch.testing.assert_close(inputs[name][:2], original)
        assert inputs[name].shape[0] == 4
        assert not inputs[name][2:].any()
    assert offset.shape == (2, 2)
    torch.testing.assert_close(visibility, torch.arange(2))
    with pytest.raises(ValueError, match="capacity"):
        predict(torch.ones(5, 3), frame, torch.ones(5, 2))
    engine.run.assert_called_once()
