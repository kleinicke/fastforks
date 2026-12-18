"""DTU camera order and the metric versus scale-invariant depth protocols."""

import numpy as np
import pytest

import _dtu


def test_reference_and_sources_stay_aligned(tmp_path):
    directory = tmp_path / "scan9"
    directory.mkdir()
    ids = np.arange(4)
    np.savez(
        directory / "cache_640x512.npz",
        pairs=np.array([[1, 2, 3], [3, 0, 2], [1, 3, 0], [1, 0, 2]]),
        images=ids,
        K=ids + 5,
        c2w=ids + 10,
        depth_gt=ids + 20,
    )
    images, cameras, depth = _dtu.sample(tmp_path, 9, ref_view=1, sources=2)
    assert images.tolist() == [1, 3, 0]
    assert cameras["intrinsics"].tolist() == [6, 8, 5]
    assert cameras["cam_to_world"].tolist() == [11, 13, 10]
    assert depth == 21
    assert cameras["depth_range"] == (425.0, 935.0)
    _, without, _ = _dtu.sample(tmp_path, 9, ref_view=1, sources=2, depth_range=False)
    assert "depth_range" not in without


def test_only_uncalibrated_depth_is_median_scaled():
    gt = np.array([0, 2, 4])
    pred = np.array([np.nan, 4, 8])
    assert _dtu.metrics(pred, gt, calibrated=False) == {"absrel": 0, "d125": 100}
    assert _dtu.metrics(pred, gt, calibrated=True) == {
        "absrel": 1,
        "d125": 0,
        "mae_mm": 3,
        "med_mm": 3,
        "le2mm": 0,
        "le4mm": 50,
    }


def test_invalid_predictions_still_count_and_missing_ground_truth_fails():
    assert _dtu.metrics(np.array([1, np.nan]), np.ones(2), calibrated=True)["d125"] == 50
    with pytest.raises(ValueError, match="no valid pixels"):
        _dtu.metrics(np.ones(2), np.zeros(2), calibrated=False)
    with pytest.raises(ValueError, match="shape"):
        _dtu.metrics(np.ones(3), np.ones(2), calibrated=True)
