"""Portable CPU SAM 3.1 mask competition and supplied-mask counting."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fastforks.promptable_segmentation.models.sam3 import model as sam3_model
from fastforks.promptable_segmentation.models.sam3.host_masks import sparse_foreground
from fastforks.promptable_segmentation.models.sam3.video31 import (
    LOW,
    NO_OBJ,
    _sparse_supplied_logits,
    supplied_mask_logits,
)


@pytest.mark.parametrize("size", [(131, 173), (69, 83), (31, 149)])
def test_sparse_foreground_matches_dense_winner(size: tuple[int, int]) -> None:
    low = np.full((4, 15, 21), -1, np.float32)
    low[0, 3:6, 5:8] = 2
    low[1] = low[0]  # earlier object wins exact ties
    low[2, -2:, -2:] = 3
    high = F.interpolate(torch.from_numpy(low)[:, None], size, mode="bilinear", align_corners=False)[:, 0]
    best, owner = high.max(dim=0)
    expected = (owner == torch.arange(len(low))[:, None, None]) & (best > 0)
    np.testing.assert_array_equal(sparse_foreground(low, size), expected.numpy())
    low[0, 0, 0] = np.nan
    assert sparse_foreground(low, size) is None
    assert sparse_foreground(np.ones_like(low), size) is None


@pytest.mark.parametrize("objects", [2, 255, 257])
def test_supplied_overlap_count_is_exact(objects: int) -> None:
    mask = torch.zeros(objects, 1, 2, 3, dtype=torch.uint8)
    mask[:, :, 0, 0] = 255
    mask[-1, :, 1, 0] = 7
    mask = mask.view(torch.bool)
    unique = mask.sum(0, dtype=torch.float32) == 1
    want = F.interpolate(
        torch.where(mask & unique, -NO_OBJ, NO_OBJ), (LOW, LOW), mode="bilinear", antialias=True, align_corners=False
    )
    torch.testing.assert_close(supplied_mask_logits(mask, (2, 3)), want, atol=0, rtol=0)


@pytest.mark.parametrize(("h", "w", "objects"), [(377, 991, 3), (17, 33, 257), (389, 521, 24)])
def test_sparse_supplied_logits_match_both_antialias_passes(h: int, w: int, objects: int) -> None:
    raw = np.zeros((objects, 1, h, 2 * w), dtype=np.uint8)[..., ::2]
    raw[:-1, :, 3:6, 2:7] = 255
    raw[-1, :, -2:, -5:] = 7
    mask = torch.from_numpy(raw.view(np.bool_))
    counts = torch.count_nonzero(mask, dim=0)
    dense = torch.where(mask & (counts == 1), -NO_OBJ, NO_OBJ)
    expected = F.interpolate(dense, (LOW, LOW), mode="bilinear", antialias=True, align_corners=False)
    assert torch.equal(_sparse_supplied_logits(mask), expected)
    assert torch.equal(supplied_mask_logits(mask, (h, w)), expected)
    assert _sparse_supplied_logits(torch.ones(3, 1, 5, 7, dtype=torch.bool)) is None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("objects", [0, 1, 5])
def test_session_masks_pack_in_groups(objects: int, device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """An incomplete final group and padding bits must not shift object or pixel indices."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    size = 27, 35
    logits = torch.randint(-1, 2, (objects, 1, 11, 9), device=device).half().transpose(-1, -2)
    monkeypatch.setattr(sam3_model, "_MASK_RESIZE_PIXELS", 2 * size[0] * size[1])
    expected = F.interpolate(logits.float(), size, mode="bilinear", align_corners=False)
    packed = sam3_model.Portable.session_masks(logits, size)
    np.testing.assert_array_equal(packed, np.packbits((expected[:, 0] > 0).cpu().numpy(), axis=-1))
