"""Small-patch replay stays local to a calibrated layout and releases memory for large forwards."""

from __future__ import annotations

import sys

import pytest
import torch

from fastforks.shared.cuda_graphs import TunableUpscaler, count_replays, graph_request


@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_upscaler_replay_defers_until_plans_are_ready() -> None:
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("local graph calibration requires Linux CUDA")

    class Upscaler(TunableUpscaler[torch.nn.PixelShuffle]):
        _capture_after = 3

        def __init__(self) -> None:
            self.net = torch.nn.PixelShuffle(2)

    runner = Upscaler()
    x = torch.randn(1, 12, 31, 29, device="cuda").contiguous(memory_format=torch.channels_last)
    with count_replays() as replays:
        for i in range(3):
            assert torch.equal(runner._net(x + i), runner.net(x + i))
        assert replays[0] == 0
        held = runner._net(x)
        assert torch.equal(runner._net(x + 1), runner.net(x + 1))
        assert replays[0] == 2
        assert torch.equal(held, runner.net(x))
        graphs = runner._graphs
        assert graphs is not None
        assert graphs.cache is not None
        assert graphs.cache.graphs
        with graph_request(allow_replay=False):
            runner._net(x.contiguous())
            assert not graphs.cache.graphs
        large = torch.randn(1, 12, 257, 256, device="cuda")
        for _ in range(5):
            runner._net(large)
        assert replays[0] == 2
        assert not graphs.cache.graphs
