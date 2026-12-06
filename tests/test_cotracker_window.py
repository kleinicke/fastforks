"""CoTracker3's 16-byte window gather (`cotracker_window`) against `cotracker_corr.window`."""

import pytest
import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import cotracker_corr, cotracker_window


def _inputs(c: int, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rng = torch.Generator(device="cuda").manual_seed(3)
    t, h, w = 4, 9, 13
    feat = torch.randn(t, h, w, c, device="cuda", generator=rng).half()
    scale = torch.tensor([w + 8.0, h + 8.0], device="cuda")
    return feat, torch.rand(*frames.shape, 2, device="cuda", generator=rng) * scale - 4  # past every border


@pytest.mark.gpu
@pytest.mark.parametrize("c", [8, 128])
def test_window_matches_cotracker_corr(c: int) -> None:
    try:
        cotracker_window.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("cotracker_window binary not built")
    frames = torch.tensor([[0, 1, 2, -1], [3, 3, 0, -4]], device="cuda")  # negative: from the end
    feat, coords = _inputs(c, frames)
    got = cotracker_window.window(feat, frames, coords)
    assert got is not None
    want = cotracker_corr.window(feat, frames, coords)
    assert torch.equal(got[0], want[0])
    assert torch.equal(got[1], want[1])


@pytest.mark.gpu
def test_window_declines_unaligned_channels() -> None:
    frames = torch.zeros(1, 2, dtype=torch.int64, device="cuda")
    feat, coords = _inputs(12, frames)
    assert cotracker_window.window(feat, frames, coords) is None
