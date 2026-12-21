"""Dense replay must leave per-image depth decisions and streamed weights eager."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from fastforks.depth.models.depth_anything_3 import model as da3
from fastforks.shared.cuda_graphs import TunableImageStage, count_replays, graph_request


def test_streamed_branches_never_enter_capture() -> None:
    runner: Any = object.__new__(da3.Portable)
    runner.ctx = SimpleNamespace(params=SimpleNamespace(stream=True))
    runner._forward_crop = lambda x: [{"depth": x}]
    runner._net = lambda _x: pytest.fail("tried to capture streamed weights")
    x = torch.zeros(1, 3, 5, 7)
    assert runner._branches_for(x)[0]["depth"] is x


@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_replayed_depth_outputs_own_storage_and_drop_old_shapes() -> None:
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("local graph calibration requires Linux CUDA")

    class Trunk(TunableImageStage[tuple[torch.Tensor, torch.Tensor | None]]):
        def _forward_crop(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
            return x.square(), None

    trunk = Trunk()
    x = torch.randn(1, 3, 7, 9, device="cuda")
    with graph_request(allow_replay=False):
        trunk._net(x)
        assert trunk._graphs is None
    with count_replays() as replays:
        with graph_request(allow_replay=True):
            trunk._net(x)
            trunk._net(x)
            assert replays[0] == 0
        with graph_request(allow_replay=True):
            held, optional = trunk._net(x)
        with graph_request(allow_replay=True):
            fresh, _ = trunk._net(x + 1)
        assert replays[0] == 2
    assert optional is None
    assert torch.equal(held, x.square())
    assert torch.equal(fresh, (x + 1).square())
    graphs: Any = trunk._graphs
    assert graphs.cache.graphs
    with graph_request(allow_replay=False):
        trunk._net(x[..., :-1])
        assert not graphs.cache.graphs
