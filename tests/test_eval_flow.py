"""Fixed-size flow evaluation preserves the original KITTI coordinate system."""

from __future__ import annotations

import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import eval_flow as ev
import fastforks
import speed_check


def test_resize_scales_each_axis_and_keeps_frame_order():
    frames = torch.stack((torch.ones(3, 5, 6), torch.zeros(3, 5, 6)))

    def predict(a, b):
        assert a.shape == b.shape == (1, 3, 10, 24)
        torch.testing.assert_close(a, torch.ones_like(a))
        assert not b.any()
        return torch.cat((a[:, :1] * 8, a[:, :1] * -6), dim=1)

    got = ev._fixed_flow(predict, frames, (10, 24), pad=False)
    torch.testing.assert_close(got, torch.tensor([2.0, -3.0])[:, None, None].expand(2, 5, 6))


def test_padding_is_bottom_right_and_preserves_flow_units():
    frames = torch.arange(2 * 3 * 4 * 7).reshape(2, 3, 4, 7).float()

    def predict(a, b):
        assert a.shape == b.shape == (1, 3, 8, 10)
        torch.testing.assert_close(a[0, :, 4:, -1], frames[0, :, -1, -1, None].expand(-1, 4))
        torch.testing.assert_close(b[0, :, -1], b[0, :, 3])
        return torch.cat((a[:, :1], b[:, :1]), dim=1)

    got = ev._fixed_flow(predict, frames, (8, 10), pad=True)
    torch.testing.assert_close(got, frames[:, 0])
    with pytest.raises(ValueError, match="before cropping"):
        ev._fixed_flow(lambda a, _b: torch.full_like(a[:, :2], float("nan")), frames, (8, 10), pad=True)
    with pytest.raises(ValueError, match="cannot pad"):
        ev._fixed_flow(predict, frames, (3, 10), pad=True)
    with pytest.raises(ValueError, match="expected flow"):
        ev._fixed_flow(lambda a, _b: a, frames, (8, 10), pad=True)


@pytest.mark.parametrize(
    "args",
    [
        ["--modes", "tensorrt", "--resize", "5x6"],
        ["--modes", "portable", "--resize", "5x6", "--engine", "test"],
        ["--modes", "tensorrt", "--engine", "test"],
        ["--modes", "tensorrt", "--engine", "test", "--refs", "a,b", "--resize", "5x6"],
        ["--modes", "portable", "--pad-to", "5x6", "--resize", "5x6"],
        ["--modes", "portable", "--resize", "0x6"],
        ["--modes", "upstream16", "--resize", "5x6"],
    ],
)
def test_bad_flags_rejected_before_loading_data(args, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval_flow.py", "--refs", "a", "--commit", "HEAD", "--out", "unused", *args])
    with pytest.raises(SystemExit) as exc:
        ev.main()
    assert exc.value.code == 2


def test_engine_provenance_shapes_and_grid(monkeypatch, tmp_path):
    p = tmp_path / "test.engine"
    p.write_bytes(b"test plan")
    shapes = {"a": (1, 3, 8, 12), "b": (1, 3, 8, 12)}
    fixed = ev.FixedInput((8, 12), engine=p)
    assert fixed.metadata()["dataset"] == "kitti2015-train-flow-resized-8x12"
    assert ev.FixedInput((8, 12), pad=True).metadata()["dataset"] == "kitti2015-train-flow-fixed-8x12"
    engine = SimpleNamespace(inputs=tuple(shapes), shapes=shapes)
    monkeypatch.setattr(fastforks, "TensorRTEngine", lambda _path: engine)
    monkeypatch.setattr(speed_check, "_device_available", lambda: 1024)
    assert fixed.engine_call() == (engine, hashlib.sha256(p.read_bytes()).hexdigest(), 1024)
    shapes["b"] = (1, 3, 8, 11)
    with pytest.raises(ValueError, match="two RGB images"):
        fixed.engine_call()


def test_nonfinite_prediction_is_not_a_valid_score(monkeypatch):
    a = np.zeros((4, 5, 3), np.uint8)
    gt = np.zeros((4, 5, 2), np.float32)
    pairs = [("000001", a, a, gt, np.ones((4, 5), bool))]

    def predict(a, b):
        return torch.full((2, 4, 5), float("nan"))

    monkeypatch.setattr(ev, "_predictor", lambda *_: (predict, None, None, {}, None))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    with pytest.raises(ValueError, match="nonfinite flow for 000001"):
        ev.evaluate("model", "tensorrt", pairs, {})
