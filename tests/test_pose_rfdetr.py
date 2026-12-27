"""RF-DETR person filtering, uncertainty fusion and empty-output contracts without model weights."""

from types import SimpleNamespace

import pytest
import torch

from fastforks.pose.models.rfdetr_keypoint.model import Portable
from fastforks.shared.rfdetr.net import log_mean_trace


def _runner(monkeypatch, threshold):
    runner = object.__new__(Portable)
    runner.ctx = SimpleNamespace(params=SimpleNamespace(score_threshold=threshold, num_select=2, num_keypoints=17))
    # One background and one person query. Unit precision gives covariance trace 2.
    points = torch.zeros(1, 2, 34, 7)
    points[..., 0] = 0.25
    points[..., 1] = 0.75
    raw = {
        "pred_logits": torch.tensor([[[8.0, -8.0], [-8.0, 4.0]]]),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5]]]),
        "pred_keypoints": points,
    }
    monkeypatch.setattr(runner, "_raw", lambda _image: raw)
    return runner


def test_person_schema_scaling_and_uncertainty_score(monkeypatch):
    runner = _runner(monkeypatch, 0.0)
    got = runner(torch.zeros(1, 3, 100, 200), None)
    assert got["keypoints"].shape == (1, 17, 2)
    torch.testing.assert_close(got["keypoints"], torch.tensor([50.0, 75.0]).expand(1, 17, 2))
    torch.testing.assert_close(got["boxes"], torch.tensor([[50.0, 25.0, 150.0, 75.0]]))
    torch.testing.assert_close(got["keypoint_scores"], torch.full((1, 17), 0.5))
    expected_score = (torch.tensor(4.0).sigmoid().log() - 0.2 * torch.tensor(2.0).log()).sigmoid()
    torch.testing.assert_close(got["scores"], expected_score[None])


@pytest.mark.parametrize("threshold", [0.5, 1.0])
def test_threshold_applies_after_uncertainty_fusion_and_keeps_empty_shapes(monkeypatch, threshold):
    # The raw class score is above 0.98, but uncertainty-fused score is below 0.5.
    got = _runner(monkeypatch, threshold)(torch.zeros(1, 3, 100, 200), None)
    assert got["keypoints"].shape == (0, 17, 2)
    assert got["keypoint_scores"].shape == (0, 17)
    assert got["boxes"].shape == (0, 4)
    assert got["scores"].shape == (0,)


def test_uncertainty_fusion_handles_sharp_precision():
    points = torch.zeros(2, 17, 7)
    points[1, :, 4] = points[1, :, 6] = 20
    got = log_mean_trace(points)
    torch.testing.assert_close(got, torch.tensor([2.0, 2.0]).log() - torch.tensor([0.0, 40.0]))


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.usefixtures("graph_lifecycle")
def test_graph_replay_reuses_fixed_network_shape_and_preserves_outputs():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from fastforks import pose  # noqa: PLC0415 - GPU-only model load
    from fastforks._core.errors import WeightsError  # noqa: PLC0415 - GPU-only model load

    try:
        model = pose.load("rf-detr-keypoint-preview", mode="kernels", device="cuda")
    except WeightsError as exc:
        pytest.skip(f"RF-DETR weights not available: {exc}")
    runner = model._runner
    x = torch.zeros(1, 3, 96, 128, device="cuda")
    y = torch.ones(1, 3, 128, 96, device="cuda")
    with torch.inference_mode():
        runner._raw(x)  # first call warms the fixed 576 x 576 network input
        first = runner._raw(x)
        retained = {key: value.clone() for key, value in first.items()}
        assert len(runner.graphs.graphs) == 1, f"no capture: {list(runner.graphs._failed)}"
        second = runner._raw(y)
        eager = runner.net(runner._prepare(y))
        for key, want in zip(("pred_boxes", "pred_logits", "pred_keypoints"), eager, strict=True):
            torch.testing.assert_close(second[key], want)
            torch.testing.assert_close(first[key], retained[key], rtol=0, atol=0)
        assert len(runner.graphs.graphs) == 1  # source image size does not create another graph
    model.release_graphs()
    assert not runner.graphs.graphs


@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
def test_person_slot_decoder_matches_upstream(monkeypatch, threshold) -> None:
    from fastforks.pose.models.rfdetr_keypoint.model import Kernels  # noqa: PLC0415

    portable = _runner(monkeypatch, threshold)
    fused = object.__new__(Kernels)
    fused.ctx = portable.ctx
    generator = torch.Generator().manual_seed(27)
    points = torch.randn(1, 13, 34, 7, generator=generator).half()
    logits = torch.randn(1, 13, 2, generator=generator).half()
    logits[:, :4] = 0  # tie at the raw top-k boundary
    raw = {
        "pred_boxes": torch.rand(1, 13, 4, generator=generator).half(),
        "pred_logits": logits,
        "pred_keypoints": points,
    }
    monkeypatch.setattr(portable, "_raw", lambda _image: raw)
    monkeypatch.setattr(fused, "_raw", lambda _image: raw)
    image = torch.zeros(1, 3, 91, 123)
    for key, expected in portable(image, None).items():
        torch.testing.assert_close(fused(image, None)[key], expected, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(("height", "width", "side"), [(1, 1, 5), (91, 123, 47), (27, 36, 80), (81, 81, 81)])
def test_square_input_matches_torch_bilinear(height: int, width: int, side: int) -> None:
    from fastforks.kernels import rfdetr_input  # noqa: PLC0415
    from fastforks.pose.models.rfdetr_keypoint.model import MEAN, STD  # noqa: PLC0415

    x = torch.rand(2, 3, height, 2 * width, device="cuda")[..., ::2]
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    y = torch.nn.functional.interpolate(x, size=(side, side), mode="bilinear", align_corners=False)
    expected = ((y - mean) / std).half()
    torch.testing.assert_close(rfdetr_input.prepare(x, mean, std, side), expected, atol=0, rtol=0)
    levels = (x * 255).round().byte()
    expected = rfdetr_input.prepare(levels / 255.0, mean, std, side)
    torch.testing.assert_close(rfdetr_input.prepare(levels, mean, std, side), expected, atol=0, rtol=0)
