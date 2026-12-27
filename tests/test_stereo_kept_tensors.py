"""Tensors that stereo networks keep between calls: a CUDA graph reads them again on every replay."""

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
        cached_mask(cache, 1, lambda: torch.zeros(1))
    assert list(cache) == [6, 7, 8, 1]  # the least recently used masks went
    assert cache[1] is made
    assert [id(t) for t in held] == [id(first), id(made)]


@pytest.mark.parametrize("module", ["c_foundationstereo.net.foundation_stereo", "foundationstereo.net.core"])
def test_the_position_table_stays_in_float32(module: str) -> None:
    """A call in float16 must not replace the table: later float32 calls would read rounded values."""
    embed = importlib.import_module(f"fastforks.stereo.models.{module}.submodule").PositionalEmbedding(8, max_len=16)
    table = embed.pe
    assert embed(torch.zeros(1, 4, 8, dtype=torch.float16)).dtype is torch.float16
    assert embed.pe is table
