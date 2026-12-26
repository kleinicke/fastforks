"""DeepForest pyramid postprocessing on small, deterministic feature maps."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, cast

import pytest
import torch

from fastforks import WeightsError, detection
from fastforks._core import registry
from fastforks.detection.models.deepforest.model import candidates, cell_anchors, decode, grid_anchors
from fastforks.detection.models.deepforest.params import ANCHOR_SIZES
from fastforks.shared.cuda_graphs import count_replays

if TYPE_CHECKING:
    from fastforks._core.cards import Mode
    from fastforks.detection.models.deepforest.model import Portable


@pytest.mark.parametrize("classes", [1, 2])
@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
def test_candidates_match_per_level_filter(classes: int, threshold: float) -> None:
    """The limit is per level, equal scores keep topk order, and the threshold is strict."""
    sizes = [(3, 5), (2, 3), (1, 1)]
    padded = (96, 160)
    cells = [cell_anchors(s) for s in ANCHOR_SIZES[: len(sizes)]]
    rng = torch.Generator().manual_seed(7)
    logits = [torch.randint(-2, 3, (1, h * w * 9, classes), generator=rng).float() for h, w in sizes]
    deltas = [torch.randn((1, h * w * 9, 4), generator=rng) for h, w in sizes]
    logits[-1].zero_()
    limit = 20
    boxes, scores, labels = [], [], []
    for cell, cl, dl, hw in zip(cells, logits, deltas, sizes, strict=True):
        values, idx = cl.sigmoid().flatten().topk(min(limit, cl.numel()))
        idx = idx[values > threshold]
        a = idx // classes
        boxes.append(decode(dl[0, a], grid_anchors(cell, hw, padded)[a]))
        scores.append(values[values > threshold])
        labels.append(idx % classes)
    got = candidates((logits, deltas, sizes), cells, padded, limit, threshold)
    torch.testing.assert_close(got, (torch.cat(boxes), torch.cat(scores), torch.cat(labels)), rtol=0, atol=0)


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("ref", ["deepforest-tree", "deepforest-bird"])
@pytest.mark.parametrize("mode", ["portable", "kernels"])
@pytest.mark.usefixtures("graph_lifecycle")
@torch.inference_mode()
def test_retinanet_graph_preserves_all_pyramid_levels(ref: str, mode: Mode) -> None:
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("needs Linux CUDA")
    card, variant = registry.resolve("detection", ref)
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"weights of {ref} not available locally: {e}")
    model = detection.load(ref, mode=mode, device="cuda")
    runner = cast("Portable", model._runner)
    for h, w in [(256, 320), (320, 256)]:
        with count_replays() as replays:
            for _ in range(3):
                x = torch.randn(1, 3, h, w, device="cuda", dtype=torch.float16)
                scores, deltas, sizes = runner._net(x)
                s, d, grids = runner._forward_crop(x)
                assert sizes == grids
                for a, b in zip(scores + deltas, s + d, strict=True):
                    assert torch.equal(a, b)
            assert replays[0] > 0
    model.release_graphs()
    assert not runner._graphs.cache.graphs
