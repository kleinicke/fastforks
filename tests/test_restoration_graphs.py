"""Small-patch replay stays local to a calibrated layout and releases memory for large forwards."""

from __future__ import annotations

import sys

import pytest
import torch

from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunableUpscaler, count_replays, graph_request, graph_tile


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


@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_edge_tiles_preserve_full_tile_replay_and_request_policy() -> None:
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("local graph calibration requires Linux CUDA")
    stage = SmallShapeGraphs(torch.square, pixels=64**2, one_shape=True)
    full = torch.rand(1, 3, 64, 64, device="cuda")
    edge = full[:, :, :, :49]
    with graph_request(allow_replay=True), count_replays() as replays:
        for i in range(3):
            with graph_tile(complete=True):
                value = stage(full + i)
            assert torch.equal(value, (full + i).square())
            with graph_tile(complete=False):
                assert torch.equal(stage(edge), edge.square())
        assert replays[0] == 2
        with graph_request(allow_replay=False), graph_tile(complete=True):
            assert torch.equal(stage(full), full.square())
        assert replays[0] == 2
    stage.release()
