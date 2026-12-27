"""The attention masks that NMRF and BridgeDepth keep between calls."""

import importlib

import pytest
import torch

from fastforks._core.upload import capture_uploads


@pytest.mark.parametrize("family", ["bridgedepth", "nmrf"])
def test_a_graph_keeps_the_masks_it_reads(family: str) -> None:
    """The cache drops masks of old sizes: a CUDA graph that reads one must hold it, or it replays from freed memory."""
    cached_mask = importlib.import_module(f"fastforks.stereo.models.{family}.net.nmp").cached_mask
    cache: dict[int, torch.Tensor] = {}
    first = cached_mask(cache, 0, lambda: torch.zeros(1))
    with capture_uploads() as held:
        assert cached_mask(cache, 0, lambda: torch.ones(1)) is first
        made = cached_mask(cache, 1, lambda: torch.ones(1))
    for size in range(2, 9):
        cached_mask(cache, size, lambda: torch.ones(1))
    assert 0 not in cache
    assert len(cache) == 4
    assert [id(t) for t in held] == [id(first), id(made)]
