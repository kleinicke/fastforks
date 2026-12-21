"""Sparse ALIKED keypoint refinement shared by the LightGlue and FlexGlue runners."""

import pytest
import torch

from fastforks.shared.aliked import lazy
from fastforks.shared.aliked.net.aliked import DKD, SDDH, simple_nms


@pytest.mark.parametrize("radius", [1, 2, 4])
@pytest.mark.parametrize("limit", [7, 2048])
@pytest.mark.parametrize("scene", ["random", "ties", "fallback", "empty"])
def test_sparse_keypoints_match_dense_unfold(radius: int, limit: int, scene: str) -> None:
    """Preserve score-order ties, border exclusion, subpixel coordinates and the mean-score fallback."""
    head = DKD(radius=radius, scores_th=0.2, top_k=-1, n_limit=limit)
    scores = torch.rand(1, 1, 73, 101, generator=torch.Generator().manual_seed(7))[..., 3:-2]
    if scene == "ties":
        scores.round_()
    elif scene == "fallback":
        scores.mul_(0.1)
    elif scene == "empty":
        scores.zero_()
    nms = simple_nms(scores, radius)
    expected = head(scores, nms_scores=nms.clone())
    points, values = lazy._keypoints(head, scores, nms)
    torch.testing.assert_close(points, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(values, expected[1], rtol=0, atol=0)


def test_empty_descriptor_shape() -> None:
    """Without a surviving keypoint, the descriptor width is still known."""
    head = SDDH(128, kernel_size=3, n_pos=16)
    levels = [torch.rand(1, 32, n, n) for n in (64, 32, 8, 2)]
    (result,) = lazy.describe(head, levels, (0, 0), (64, 64), [torch.empty(0, 2)])
    assert result.shape == (0, 128)
    assert result.dtype == head.agg_weights.dtype
