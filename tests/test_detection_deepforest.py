"""DeepForest pyramid postprocessing on small, deterministic feature maps."""

from __future__ import annotations

import pytest
import torch

from fastforks.detection.models.deepforest.model import candidates, cell_anchors, decode, grid_anchors
from fastforks.detection.models.deepforest.params import ANCHOR_SIZES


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
