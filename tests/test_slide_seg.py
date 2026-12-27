"""`slide_seg`: both passes around a sliding-window ViT against PyTorch's resize, crops, mean and argmax in float32."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks.kernels import slide_seg
from fastforks.shared.seg_size import target_size
from fastforks.shared.seginfer import resize, slide

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CROP, STEP, PATCH, CLASSES = 56, 37, 14, 21


def _windows(size: tuple[int, int]) -> slide_seg.Windows:
    h, w = target_size(*size, ("mmseg", 9999, CROP))
    ys, xs = (tuple(min(i * STEP, n - CROP) for i in range(-(-(n - CROP) // STEP) + 1)) for n in (h, w))
    return slide_seg.Windows((h, w), ys, xs, CROP, PATCH)


@pytest.mark.gpu
@pytest.mark.parametrize("size", [(64, 91), (200, 60), (56, 56), (28, 28), (5, 3), (1, 1)])
@torch.inference_mode()
def test_patch_rows_match_resize_crop_and_unfold(size: tuple[int, int]) -> None:
    """Batch 2, float32 and uint8 levels: within the rounding to float16."""
    gen = torch.Generator("cuda").manual_seed(0)
    image = torch.randint(0, 256, (2, 3, *size), device="cuda", dtype=torch.uint8, generator=gen)
    win = _windows(size)._replace(patch=10)  # 56 px: padded to 6 patches
    mean, std = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in (MEAN, STD))
    x = (resize(image.float() / 255, win.size) - mean) / std
    crops = torch.cat([x[:, :, y : y + CROP, z : z + CROP] for y in win.ys for z in win.xs])
    want = F.pad(crops, (2, 2, 2, 2)).unfold(2, 10, 10).unfold(3, 10, 10).permute(0, 2, 3, 1, 4, 5).flatten(3)
    for levels in (image, image.float() / 255):
        rows = slide_seg.patch_rows(levels, win, 304, mean=MEAN, std=STD)
        assert not rows[:, 0].any()
        assert not rows[..., 300:].any()
        assert (rows[:, 1:, :300].float() - want.flatten(1, 2)).abs().max() < 2e-3


@pytest.mark.gpu
@pytest.mark.parametrize("size", [(64, 91), (200, 60), (56, 56), (20, 31), (5, 3), (300, 400)])
@torch.inference_mode()
def test_labels_and_logits_match_the_sliding_window(size: tuple[int, int]) -> None:
    """Logits within float32 rounding of PyTorch's; the labels are exactly their argmax."""
    gen, win, b = torch.Generator("cuda").manual_seed(0), _windows(size), 2
    n, g = len(win.ys) * len(win.xs) * b, win.grid
    scores = torch.full((n, 1 + g * g, CLASSES + 3), 99.0, device="cuda", dtype=torch.float16)  # unused: not read
    scores[:, 1:, :CLASSES] = torch.randn(n, g * g, CLASSES, device="cuda", generator=gen) * 5
    maps = scores[:, 1:, :CLASSES].float().transpose(1, 2).unflatten(2, (g, g))
    rows = iter(F.interpolate(maps, (CROP, CROP), mode="bilinear").split(b * len(win.xs)))
    crops = slide(lambda _: next(rows), torch.empty(b, 3, *win.size, device="cuda"), (CROP, CROP), (STEP, STEP))
    want = resize(crops, size)
    logits = slide_seg.logits(scores, win, CLASSES, b, size)
    assert (logits - want).abs().max() < 1e-3
    assert torch.equal(slide_seg.labels(scores, win, CLASSES, b, size), logits.argmax(1))


@pytest.mark.gpu
@torch.inference_mode()
def test_labels_of_ties_and_not_finite_scores() -> None:
    """Equal scores: the first class; infinite and NaN ones: as `argmax` of the logits."""
    size = (64, 91)
    win = _windows(size)
    n, g = len(win.ys) * len(win.xs), win.grid
    scores = torch.zeros((n, 1 + g * g, 24), device="cuda", dtype=torch.float16)
    assert not slide_seg.labels(scores, win, CLASSES, 1, size).any()
    scores[0, 3, 7], scores[0, 9, 5], scores[-1, 2, 4] = torch.nan, torch.inf, -torch.inf
    logits = slide_seg.logits(scores, win, CLASSES, 1, size)
    assert torch.equal(slide_seg.labels(scores, win, CLASSES, 1, size), logits.argmax(1))


@pytest.mark.gpu
@torch.inference_mode()
def test_unsupported_tensors_are_refused() -> None:
    win = _windows((64, 91))
    with pytest.raises(ValueError, match="slide_seg"):
        slide_seg.patch_rows(torch.zeros(1, 4, 64, 91, device="cuda"), win, 592, mean=MEAN, std=STD)
    with pytest.raises(ValueError, match="slide_seg"):
        slide_seg.labels(torch.zeros(1, 17, 24, device="cuda"), win, CLASSES, 1, (64, 91))
