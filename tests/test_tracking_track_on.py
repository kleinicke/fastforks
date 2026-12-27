"""Track-On2: the support grid, the memory extension and the deformable sampling (no weights)."""

from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from fastforks.tracking.models.track_on.kernels import _memory_block
from fastforks.tracking.models.track_on.model import grid, track
from fastforks.tracking.models.track_on.net.track_on import D, Frame, MHABlock, TrackOn2, msda_sample
from fastforks.tracking.models.track_on.params import Params


def test_support_grid_matches_upstream() -> None:
    g = grid(3, 100, 128, torch.device("cpu"))  # upstream get_points_on_a_grid(3, (100, 128)): margin 128 / 64
    want = torch.tensor([[2.0, 2.0], [64.0, 2.0], [126.0, 2.0], [2.0, 50.0], [64.0, 50.0], [126.0, 50.0]])
    torch.testing.assert_close(g[:6], want)
    assert g.shape == (9, 2)
    torch.testing.assert_close(grid(1, 100, 128, torch.device("cpu")), torch.tensor([[64.0, 50.0]]))


def test_extend_memory_keeps_the_current_slot() -> None:
    t = torch.arange(2 * 5 * 3, dtype=torch.float32).view(1, 10, 3)
    out = TrackOn2.extend_memory(t, 18)
    assert out.shape == (1, 19, 3)
    torch.testing.assert_close(out[:, -1], t[:, -1])
    torch.testing.assert_close(out[:, [0, -2]], t[:, [0, -2]])  # align_corners: the ends stay


def test_msda_sample_is_weighted_grid_sample() -> None:
    torch.manual_seed(0)
    shapes = [(4, 6), (2, 3)]
    value = torch.randn(1, 4 * 6 + 2 * 3, 2, 5)
    loc = torch.rand(1, 3, 2, 2, 1, 2)
    w = torch.rand(1, 3, 2, 2, 1)
    out = msda_sample(value, shapes, loc, w)
    assert out.shape == (1, 3, 10)
    want = torch.zeros(1, 3, 2, 5)
    start = 0
    for lvl, (h, wl) in enumerate(shapes):
        v = value[0, start : start + h * wl].permute(1, 2, 0).reshape(2, 5, h, wl)
        start += h * wl
        for head in range(2):
            g = 2 * loc[0, :, head, lvl, 0] - 1  # [Q, 2]
            s = F.grid_sample(v[head : head + 1], g[None, :, None], align_corners=False)[0, :, :, 0].T  # [Q, 5]
            want[0, :, head] += s * w[0, :, head, lvl, 0, None]
    torch.testing.assert_close(out, want.flatten(2))


@pytest.mark.parametrize("newest", [True, False])
@pytest.mark.parametrize("live", [0, 3])
def test_compact_memory_drops_masked_keys(live: int, *, newest: bool) -> None:
    torch.manual_seed(212)
    block = MHABlock().eval()
    with torch.no_grad():
        block.mha.in_proj_weight.normal_(std=0.01)
        block.mha.in_proj_bias.zero_()
    values = torch.randn(2, 6, D)
    x = values + torch.randn(1, 6, D)
    mask = torch.ones(2, 6, dtype=torch.bool)
    mask[0, -live - 1 :] = False
    mask[1, -1] = False  # a point newly activated in a later frame
    expected = block(x, x, values, mask)
    x, values, mask = (t[:, -live - 1 :] for t in (x, values, mask))
    actual = _memory_block(block, x, values, ~mask[:, None, None], newest=newest)
    torch.testing.assert_close(actual, expected[:, -1 if newest else -live - 1 :])


@pytest.mark.parametrize("length", [2, 4, 12])
def test_compact_history_starts_at_first_query_and_rolls_over(length: int) -> None:
    net = Mock(spec=TrackOn2, size=(8, 8))
    net.sample.side_effect = lambda _frame, xy: xy[:, :1].expand(-1, D)
    params = Params("test", 1.0, 8, 8, memory=3, support_grid=0)
    queries = torch.tensor([[length - 1, 3.0, 4.0], [1.0, 1.0, 1.0]])
    frame = Frame([], torch.empty(0), [], torch.empty(0))

    def run(*, compact: bool) -> tuple[dict[str, torch.Tensor], list[int]]:
        lengths = []

        def step(
            q: torch.Tensor, mask: torch.Tensor, memory: torch.Tensor, _frame: Frame
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            lengths.append(memory.shape[1])
            updated = q + memory.masked_fill(mask[..., None], 0).sum(1)
            return updated[:, :2], updated[:, 0], updated

        result = track(
            net,
            lambda _t: torch.zeros(1, 3, 8, 8),
            length,
            (8, 8),
            queries,
            params,
            None,
            features=lambda video: [frame] * len(video),
            step=step,
            compact_history=compact,
        )
        return result, lengths

    eager, original_lengths = run(compact=False)
    actual, lengths = run(compact=True)
    assert original_lengths == [params.memory] * (length - 1)
    assert lengths == [min(t, params.memory) for t in range(length - 1)]
    torch.testing.assert_close(actual, eager, rtol=0, atol=0)
