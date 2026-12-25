"""SAM 3.1 text-prompt video with late and short-lived instances."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from fastforks import InputError, WeightsError, promptable_segmentation
from fastforks._core import registry
from fastforks.promptable_segmentation.models.sam3.session_output import PendingFrame
from fastforks.promptable_segmentation.models.sam3.session_tracking import Group, add_objects


def _circles(length: int, last_blue: int) -> tuple[list[np.ndarray], list[tuple[np.ndarray, ...]]]:
    frames = []
    objects = []
    for t in range(length):
        image = Image.new("RGB", (256, 160), (231, 227, 216))
        circles = [(48 + t, (202, 39, 19))]
        if 5 <= t <= last_blue:
            circles.append((174 - t, (32, 63, 193)))
        masks = []
        for x, color in circles:
            box = (x - 26, 49, x + 26, 101)
            ImageDraw.Draw(image).ellipse(box, fill=color, outline=(10, 15, 12), width=3)
            mask = Image.new("1", image.size)
            ImageDraw.Draw(mask).ellipse(box, fill=1)
            masks.append(np.asarray(mask))
        frames.append(np.asarray(image))
        objects.append(tuple(masks))
    return frames, objects


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.parametrize(
    ("device", "mode"),
    [
        ("cpu", "portable"),
        pytest.param("cuda", "portable", marks=pytest.mark.gpu),
        pytest.param("cuda", "kernels", marks=pytest.mark.gpu),
    ],
)
def test_text_video_late_birth(device: str, mode: str) -> None:
    """The pinned upstream session confirms a second circle from its first appearance at frame five."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    card, variant = registry.resolve("promptable_segmentation", "sam3.1")
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as error:
        pytest.skip(str(error))
    model = promptable_segmentation.load("sam3.1", mode=mode, device=device)
    frames, targets = _circles(16, 15)
    with pytest.raises(InputError, match="nonempty"):
        model.concept_video(frames, text="   ")
    with pytest.raises(InputError, match="positive integer"):
        model.concept_video(frames, text="circle", max_objects=0)
    with pytest.raises(InputError, match="no frames"):
        model.concept_video([], text="circle")
    for short in (frames[:1], frames[:2]):
        for frame in model.concept_video(short, text="circle"):
            assert frame.ids.shape == frame.scores.shape == (0,)
            assert frame.boxes_xywh.shape == (0, 4)
            assert frame.masks.dtype == torch.bool
            assert frame.masks.shape == (0, *short[0].shape[:2])
    with pytest.raises(InputError, match="one size"):
        model.concept_video([frames[0], frames[1][:-1]], text="circle")
    results = model.concept_video(frames, text="circle")
    assert len(results) == len(frames)
    for result, masks in zip(results, targets, strict=True):
        assert result.ids.tolist() == list(range(len(masks)))
        np.testing.assert_array_equal(np.asarray(result.masks).any(0), np.asarray(result.masks).sum(0))
        for i, expected in enumerate(masks):
            predicted = np.asarray(result.masks[i])
            assert (predicted & expected).sum() / (predicted | expected).sum() > 0.97
            assert float(result.scores[i]) > 0.85
            row, col = np.where(expected)
            box = [col.min() / 256, row.min() / 160, np.ptp(col) / 256, np.ptp(row) / 160]
            np.testing.assert_allclose(np.asarray(result.boxes_xywh[i]), box, atol=0.02, rtol=0)
    for one, frame in zip(model.iter_concept_video(frames, text="circle"), results, strict=True):
        for name in ("ids", "scores", "boxes_xywh", "masks"):
            np.testing.assert_array_equal(np.asarray(getattr(one, name)), np.asarray(getattr(frame, name)))
    if device == "cuda" and mode == "kernels":
        short, _ = _circles(12, 6)
        assert all(r.ids.tolist() == [0] for r in model.concept_video(short, text="circle"))
        assert all(r.ids.tolist() == [0] for r in model.concept_video(frames, text="circle", max_objects=1))


def test_pending_boxes_precede_overlap_resolution() -> None:
    masks = np.zeros((3, 5, 13), dtype=np.bool_)
    masks[0, 1:4, 2:8] = True
    masks[1, 2:5, 6:11] = True
    masks[2] = True
    pending = PendingFrame(np.arange(3), np.ones(3), np.array([0.75, 0.75, 1.0]), np.packbits(masks, axis=-1), (5, 13))
    out = pending.resolve(np.array([True, True, False]))
    assert out["ids"].tolist() == [0, 1]
    np.testing.assert_array_equal(out["masks"][0], masks[0])
    np.testing.assert_array_equal(out["masks"][1], masks[1] & ~masks[0])
    np.testing.assert_allclose(out["boxes_xywh"][1], [6 / 13, 2 / 5, 4 / 13, 2 / 5])


def test_single_pixel_box_matches_upstream_multiplex() -> None:
    masks = np.zeros((1, 3, 10), dtype=bool)
    masks[0, 2, 9] = True
    pending = PendingFrame(np.arange(1), np.ones(1), np.ones(1), np.packbits(masks, axis=-1), (3, 10))
    box = pending.resolve(np.array([True]))["boxes_xywh"][0]
    np.testing.assert_allclose(box, [9 / 10, 2 / 3, 0, 0])


def test_group_retires_buckets_and_preserves_partial_slots() -> None:
    group = Group(0, list(range(35)))
    group.spatial[0] = torch.arange(3)
    group.pointers[0] = torch.arange(3)
    group.prune(set(range(16, 32)) | {0, 6, 34})
    assert group.slots == [None, 1, 2, 3, 4, 5, None, *range(7, 16), 32, 33, None]
    assert group.available == 13
    assert group.spatial[0].tolist() == group.pointers[0].tolist() == [0, 2]
    groups = [group]
    add_objects(groups, 3, [35, 36])
    assert len(groups) == 1
    assert group.slots[-2:] == [35, 36]
    group.prune(set(group.ids))
    assert not group.slots


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.gpu
def test_reusable_video_embeddings_match_fresh_prompts() -> None:
    card, variant = registry.resolve("promptable_segmentation", "sam3.1")
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as error:
        pytest.skip(str(error))
    model = promptable_segmentation.load("sam3.1", mode="kernels", device="cuda")
    frames, _ = _circles(3, 0)
    spatial = model.get_video_embeddings(frames)
    assert len(spatial) == len(frames)
    assert all(feature.device.type == "cpu" for feature in spatial.features)
    for feature in spatial.features:
        assert not feature.is_pinned()
        assert feature.untyped_storage().nbytes() == feature.numel() * feature.element_size()
    box = [12, 19, 110, 125]
    expected, actual = model.video(frames, input_boxes=box), model.video(spatial, input_boxes=box)
    for name in ("masks", "pred_masks", "object_score_logits"):
        assert torch.equal(getattr(expected, name), getattr(actual, name))
    query = model.get_video_embeddings(frames, prompts="text")
    for a, b in zip(model.concept_video(frames, text="circle"), model.concept_video(query, text="circle"), strict=True):
        for name in ("ids", "scores", "boxes_xywh", "masks"):
            assert torch.equal(getattr(a, name), getattr(b, name))
    with pytest.raises(InputError, match="different prompt preprocessing"):
        model.concept_video(spatial, text="circle")
    with pytest.raises(InputError, match="different prompt preprocessing"):
        model.video(query, input_boxes=box)
