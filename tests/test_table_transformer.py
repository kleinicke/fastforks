"""Table Transformer graph lifecycle and unfiltered prediction parity on repeated pages."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, cast

import pytest
import torch

from fastforks import WeightsError, detection
from fastforks._core import registry
from fastforks.shared.cuda_graphs import count_replays

if TYPE_CHECKING:
    from fastforks._core.cards import Mode
    from fastforks.detection.models.table_transformer.model import Portable


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["portable", "kernels"])
@pytest.mark.parametrize("ref", ["tatr-detection", "tatr-structure", "tatr-structure-v1.1"])
@pytest.mark.usefixtures("graph_lifecycle")
@torch.inference_mode()
def test_table_graph_replays_new_pages_and_releases_old_size(ref: str, mode: Mode) -> None:
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("needs Linux CUDA")
    card, variant = registry.resolve("detection", ref)
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"weights of {ref} not available locally: {e}")
    model = detection.load(ref, mode=mode, device="cuda")
    eager = detection.load(ref, mode=mode, device="cuda", cuda_graphs=False)
    runner = cast("Portable", model._runner)
    graphs = runner.graphs
    assert graphs is not None
    assert graphs.cache is not None
    assert cast("Portable", eager._runner).graphs is None

    for h, w in [(240, 320), (320, 240)]:
        page = torch.randint(256, (3, h, w), device="cuda", dtype=torch.uint8)
        model(page)
        assert not graphs.cache.graphs
        with count_replays() as replays:
            for x in (page.flip(-1), page.flip(-2)):
                got, want = model(x), eager(x)
                assert torch.equal(got.boxes, want.boxes)
                assert torch.equal(got.scores, want.scores)
                assert torch.equal(got.labels, want.labels)
        assert replays[0]
        assert len(graphs.cache.graphs) == 1

    # Random images can have no detections. Check every query before filtering, including on another stream.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), count_replays() as replays:
        for _ in range(3):
            batch = torch.randn(1, 3, 224, 320, device="cuda", dtype=runner.dt).contiguous(memory_format=runner.mf)
            for actual, expected in zip(graphs(batch), runner._network(batch), strict=True):
                assert torch.equal(actual, expected)
        assert replays[0]
    stream.synchronize()
    model.release_graphs()
    assert not graphs.cache.graphs
