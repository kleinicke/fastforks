"""Partial stereo graph boundaries and capture-safe positional embeddings."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from fastforks.shared.cuda_graphs import SmallShapeGraphs, count_replays, graph_request
from fastforks.shared.edgenext.net.edgenext import PositionalEncodingFourier
from fastforks.stereo.models.dlnr import model as dlnr

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("graph_lifecycle")]


def test_dlnr_checks_the_sign_after_replay() -> None:
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("local graph calibration requires Linux CUDA")

    class Predict(dlnr.Portable):
        def __init__(self) -> None:
            self.net: Any = SimpleNamespace(normalizationRefinement=refine)

        def _forward_pair(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"flow": (left - right)[:, :1]}

    calls = []

    def refine(flow: torch.Tensor, _left: torch.Tensor, _right: torch.Tensor) -> torch.Tensor:
        calls.append(torch.cuda.is_current_stream_capturing())
        return torch.full_like(flow, 0.5)

    runner = Predict()
    black = torch.zeros(1, 3, 32, 32, device="cuda")
    white = black + 255
    with count_replays() as count:
        for left, right, expected in ((white, black, -2), (white, black, -2), (black, white, 1.5)):
            output = runner(left=left, right=right)["disparity"]
            assert (output == expected).all()
        assert count[0] == 2
    assert calls == [False]
    runner.release_graphs()


def test_edgenext_positions_capture_without_host_copy() -> None:
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("requires NVIDIA CUDA")
    net = PositionalEncodingFourier(dim=64).cuda().eval()
    x = torch.zeros(2, 7, 11, device="cuda")

    def positions(image: torch.Tensor) -> torch.Tensor:
        return net(image.shape)

    graphs = SmallShapeGraphs(positions, pixels=4096)
    with torch.inference_mode(), graph_request(allow_replay=False):
        expected = positions(x)
    with torch.inference_mode(), count_replays() as count:
        for _ in range(3):
            assert torch.equal(graphs(x), expected)
        assert count[0] == 2
    graphs.release()
