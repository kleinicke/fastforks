"""Weight-free checks of the SAM 3 detector's PyTorch modules."""

from __future__ import annotations

import pytest
import torch

from fastforks.promptable_segmentation.models.sam3.net import sam3


@pytest.mark.parametrize("scores", [[], [0.75], [0.625, 0.875, 0.625]])
def test_prefiltered_queries_sort_without_a_second_nonzero(scores, monkeypatch):
    from fastforks.promptable_segmentation._runner import FilteredConcepts  # noqa: PLC0415
    from fastforks.promptable_segmentation.models.sam3.model import Portable  # noqa: PLC0415

    runner = Portable.__new__(Portable)
    q = len(scores)
    raw = {
        "scores": torch.tensor(scores),
        "boxes": torch.arange(q * 4).reshape(q, 4).float(),
        "pred_masks": torch.arange(q).float()[:, None, None].expand(q, *runner.mask_size),
    }
    selected = FilteredConcepts(raw, 0.5)
    expected = runner.select_concepts(raw, 0.5)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "nonzero", lambda *_: pytest.fail("the detector already gathered these queries"))
        actual = runner.select_concepts(selected, 0.5)
    torch.testing.assert_close(dict(actual), expected, rtol=0, atol=0)
    # A different threshold still filters strictly, including exact ties.
    torch.testing.assert_close(runner.select_concepts(selected, 0.625), runner.select_concepts(raw, 0.625))


def test_float16_box_bias_is_the_rounded_float32_bias():
    torch.manual_seed(0)
    decoder = sam3.DetrDecoder(depth=1, queries=5)
    ref = torch.rand(2, 5, 4) * 0.5 + 0.25  # cxcywh inside the image
    with torch.inference_mode():
        want = decoder.rpb(ref, 6, 7)
        decoder.layers[0].vision_cross_attn.half()  # as `half_parts`: the bias MLPs stay float32
        got = decoder.rpb(ref, 6, 7)
        compiled = torch.compile(decoder.rpb, backend="eager", fullgraph=True)
        assert torch.equal(compiled(ref, 6, 7), got)
    assert want.dtype == torch.float32
    assert got.dtype == torch.float16
    assert torch.equal(got, want.half())


def test_batched_exemplar_pool_matches_per_axis_sampler():
    from fastforks.promptable_segmentation.models.sam3.model import _pool_axes  # noqa: PLC0415
    from fastforks.promptable_segmentation.models.sam3.params import GRID  # noqa: PLC0415

    # Pixel boundaries, subpixel and clipped boxes, plus the widest accepted box spanning three images.
    edge = torch.tensor([[0.5, 0.5, 1, 1], [0.5, 0.5, 3, 3], [0, 0, 1e-5, 0.1], [1, 1, 0.5, 1]])
    points = torch.rand(252, 2, 2, generator=torch.Generator().manual_seed(7)) * 3 - 1
    low, high = points.sort(1).values.unbind(1)
    boxes = torch.cat((edge, torch.cat(((low + high) / 2, high - low), dim=1)))
    for n in (0, 1, 16, 256):
        want = sam3.roi_weights(boxes[:n], GRID, GRID)
        got = _pool_axes(boxes[:n])
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_exemplars_preserve_axis_order_labels_and_padding():
    from fastforks.promptable_segmentation.models.sam3.model import exemplars  # noqa: PLC0415
    from fastforks.promptable_segmentation.models.sam3.params import BOX_BUCKET, GRID  # noqa: PLC0415

    boxes = torch.tensor([[-0.125, 0.25, 0.375, 0.75], [0.125, 0.625, 0.875, 1.125]])
    labels = torch.tensor([1, 0])
    expected = torch.tensor([[0.125, 0.5, 0.5, 0.5], [0.5, 0.875, 0.75, 0.5]])
    rows, cols = sam3.roi_weights(expected, GRID, GRID)
    for pad in (0, BOX_BUCKET):
        ex = exemplars(boxes, labels, torch.device("cpu"), pad)
        for actual, want in zip(ex[:4], (expected, labels, rows, cols), strict=True):
            assert torch.equal(actual[0, :2], want)
            assert not actual[0, 2:].count_nonzero()
        if pad:
            assert torch.equal(ex.valid, (torch.arange(BOX_BUCKET) < 2).float()[None])
        else:
            assert ex.valid is None


@torch.inference_mode()
def test_box_bias_matches_independent_axes():
    torch.manual_seed(7)
    decoder = sam3.DetrDecoder(depth=1, queries=7)
    ref = torch.rand(2, 7, 4)
    cx, cy, width, height = ref.unbind(-1)

    def distances(center, extent, size):
        edges = torch.stack((center - 0.5 * extent, center + 0.5 * extent), dim=-1)
        delta = (torch.arange(size)[:, None] / size - edges[..., None, :]) * 8
        return delta.sign() * (delta.abs() + 1).log2() / 3

    for h, w in ((1, 1), (8, 8), (9, 13), (72, 72)):
        ex = decoder.box_rpb_embed_x(distances(cx, width, w)).permute(0, 3, 1, 2)
        ey = decoder.box_rpb_embed_y(distances(cy, height, h)).permute(0, 3, 1, 2)
        expected = (ey[..., None] + ex[..., None, :]).flatten(-2)
        for dtype in (torch.float32, torch.float16):
            decoder.layers[0].vision_cross_attn.to(dtype)
            bias = decoder.rpb(ref, h, w)
            assert not bias[:, :, 0].count_nonzero()
            torch.testing.assert_close(bias[:, :, 1:], expected.to(dtype), rtol=0, atol=0)
