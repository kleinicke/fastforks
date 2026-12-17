"""Portable filtering of SAM 3.1 text detector proposals in the upstream query order."""

from __future__ import annotations

import torch


def score_order_nms(  # noqa: PLR0913 - score threshold, overlap metric and query order
    scores: torch.Tensor, masks: torch.Tensor, cutoff: float, limit: float, *, iom: bool, presorted: bool = False
) -> torch.Tensor:
    """Return keep flags for batched masks. Compute intersections only between valid queries."""
    keep = torch.zeros_like(scores, dtype=torch.bool)
    for batch in range(len(scores)):
        order = (
            torch.arange(scores.shape[1], device=scores.device) if presorted else scores[batch].argsort(descending=True)
        )
        queries = order[scores[batch, order] > cutoff]
        if len(queries) == 0:
            continue
        binary = (masks[batch, queries] > 0).flatten(1).float()
        intersection = (binary @ binary.T).float()
        area = binary.sum(1)
        denominator = (
            torch.minimum(area[:, None], area[None, :]) if iom else area[:, None] + area[None, :] - intersection
        )
        # The candidate set is small after thresholding. Make the greedy decisions
        # in a single CPU pass to avoid one device synchronization per selected mask.
        conflict = (intersection / (denominator + 1e-8) > limit).cpu().numpy()
        selected = []
        for i in range(len(queries)):
            if not any(conflict[j, i] for j in selected):
                selected.append(i)
        keep[batch, queries[selected]] = True
    return keep
