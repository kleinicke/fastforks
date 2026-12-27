"""RF-DETR COCO label mapping, threshold, detection cap and empty-output contracts without model weights."""

from types import SimpleNamespace

import pytest
import torch

from fastforks.detection.models.rfdetr.model import Portable, class_map
from fastforks.shared.rfdetr.build import Arch
from fastforks.shared.rfdetr.net import RFDETR, corner_boxes, proposals, select_top, used


def _runner(monkeypatch, max_detections=100, *, masks=False):
    runner = object.__new__(Portable)
    params = SimpleNamespace(max_detections=max_detections, segmentation_head=masks, num_select=3)
    runner.ctx = SimpleNamespace(params=params)
    runner.ids = class_map(91)
    logits = torch.full((1, 3, 91), -9.0)
    logits[0, 0, 1] = 3.0  # COCO id 1 (person) -> 0, score 0.95
    logits[0, 1, 12] = 4.0  # unused COCO id 12 -> dropped although it scores best
    logits[0, 2, 13] = 1.0  # COCO id 13 (stop sign) -> 11, score 0.73
    raw = {"pred_logits": logits, "pred_boxes": torch.tensor([[[0.5, 0.5, 1.0, 1.0]] * 3])}
    if masks:
        raw["pred_masks"] = torch.ones(1, 3, 4, 4)
    monkeypatch.setattr(runner, "_raw", lambda _image: raw)
    return runner


def test_class_map_drops_background_and_unused_ids():
    ids = class_map(91)
    assert ids[0] == -1
    assert ids[1] == 0
    assert ids[90] == 79  # toothbrush
    assert int((ids >= 0).sum()) == 80  # coco-80


def test_labels_threshold_and_input_pixels(monkeypatch):
    got = _runner(monkeypatch)(torch.zeros(1, 3, 100, 200), 0.5)
    assert got["labels"].tolist() == [0, 11]
    torch.testing.assert_close(got["scores"], torch.tensor([3.0, 1.0]).sigmoid())
    torch.testing.assert_close(got["boxes"], torch.tensor([[0.0, 0.0, 200.0, 100.0]] * 2))
    assert _runner(monkeypatch)(torch.zeros(1, 3, 100, 200), 0.8)["labels"].tolist() == [0]


def test_max_detections_and_seg_masks(monkeypatch):
    got = _runner(monkeypatch, max_detections=1, masks=True)(torch.zeros(1, 3, 100, 200), 0.5)
    assert got["labels"].tolist() == [0]
    assert got["masks"].shape == (1, 100, 200)
    assert got["masks"].dtype == torch.bool


@pytest.mark.parametrize("masks", [False, True])
def test_no_detection_keeps_shapes(monkeypatch, masks):
    got = _runner(monkeypatch, masks=masks)(torch.zeros(1, 3, 100, 200), 1.0)
    assert got["boxes"].shape == (0, 4)
    assert got["scores"].shape == (0,)
    assert got["labels"].shape == (0,)
    if masks:
        assert got["masks"].shape == (0, 100, 200)


def test_only_returned_masks_are_resized(monkeypatch):
    """Invalid classes, repeated queries, exact ties and the detection cap precede the expensive resize."""
    runner = _runner(monkeypatch, max_detections=2, masks=True)
    runner.ctx.params.num_select = 5
    raw = runner._raw(None)
    raw["pred_logits"][0, 0, 2] = 3.0
    raw["pred_logits"][0, 1, 0] = 5.0
    raw["pred_masks"] = torch.arange(-8, 40, dtype=torch.float16).reshape(1, 3, 4, 4)
    seen = []
    original = torch.nn.functional.interpolate

    def record(x, *args, **kwargs):
        seen.append((x.shape, x.dtype))
        return original(x, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "interpolate", record)
    got = runner(torch.zeros(1, 3, 13, 17), 0.5)
    assert got["labels"].tolist() == [0, 1]
    assert seen == [((2, 1, 4, 4), torch.float32)]
    expected = original(raw["pred_masks"][:, :1].float(), (13, 17), mode="bilinear", align_corners=False)
    assert torch.equal(got["masks"], (expected[0] > 0).expand(2, -1, -1))


@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
def test_segmentation_matches_full_postprocess(monkeypatch, threshold):
    """Compare every public tensor to the resize of all selected masks, including exact threshold ties."""
    runner = _runner(monkeypatch, max_detections=27, masks=True)
    runner.ctx.params.num_select = 150
    g = torch.Generator().manual_seed(151)
    raw = {
        "pred_logits": torch.zeros(1, 17, 91, dtype=torch.float16),
        "pred_boxes": torch.randn(1, 17, 4, generator=g).half(),
        "pred_masks": torch.randn(1, 17, 19, 13, generator=g).half(),
    }
    raw["pred_logits"][:, :, 6:] = -2
    raw["pred_logits"][:, ::2, 1:3] = 2
    monkeypatch.setattr(runner, "_raw", lambda _: raw)
    monkeypatch.setattr("fastforks.detection.models.rfdetr.model._MASK_RESIZE_PIXELS", 3 * 31 * 39)
    scores, labels, queries = select_top(raw["pred_logits"].float(), 150)
    full = {"scores": scores[0], "boxes": corner_boxes(raw["pred_boxes"].float(), queries, torch.tensor([[31, 39]]))[0]}
    masks = raw["pred_masks"][0, queries[0]].float()[:, None]
    masks = torch.nn.functional.interpolate(masks, size=(31, 39), mode="bilinear", align_corners=False)[:, 0] > 0
    labels = runner.ids[labels[0]]
    keep = ((labels >= 0) & (full["scores"] > threshold)).nonzero()[:, 0][:27]
    got = runner(torch.zeros(1, 3, 31, 39), threshold)
    for name in ("scores", "boxes"):
        assert torch.equal(got[name], full[name][keep])
    assert torch.equal(got["labels"], labels[keep])
    assert torch.equal(got["masks"], masks[keep])


def test_a_batch_runs_the_network_once(monkeypatch):
    runner = _runner(monkeypatch)
    one = runner._raw(None)
    raw = {k: torch.cat([v, v]) for k, v in one.items()}
    raw["pred_logits"][1, 2, 13] = -9.0  # the second image loses the stop sign
    calls = []
    monkeypatch.setattr(runner, "_raw", lambda image: calls.append(image.shape) or raw)
    got = runner.detect_batch(torch.zeros(2, 3, 100, 200), 0.5)
    assert calls == [(2, 3, 100, 200)]
    assert [g["labels"].tolist() for g in got] == [[0, 11], [0]]
    torch.testing.assert_close(got[1]["boxes"], torch.tensor([[0.0, 0.0, 200.0, 100.0]]))


def test_only_the_used_tensors_are_loaded():
    """The first query group's tensors, its first queries; anything else that is unknown or missing is an error."""
    net = RFDETR(Arch(16, 1, 32, 1, 3, 3, 90, 0, segmentation_head=False))
    want = net.state_dict()
    state = {k: v.clone() for k, v in want.items()}
    for k in ("refpoint_embed.weight", "query_feat.weight"):  # 2 groups of 5 queries
        state[k] = torch.cat((want[k], torch.ones(7, want[k].shape[1])))
    state["transformer.enc_output.1.weight"] = state["transformer.enc_out_bbox_embed.12.layers.0.bias"] = torch.ones(1)
    state["backbone.0.encoder.encoder.embeddings.mask_token"] = state["_kp_active_mask"] = torch.ones(1)
    net.load_state_dict(used(state, 3))
    assert all(torch.equal(v, want[k]) for k, v in net.state_dict().items())
    with pytest.raises(RuntimeError, match=r"Unexpected key.*other"):
        net.load_state_dict(used(state | {"other": torch.ones(1)}, 3))
    del state["refpoint_embed.weight"], state["transformer.enc_output.0.bias"]
    with pytest.raises(RuntimeError, match=r"Missing key.*enc_output\.0\.bias.*refpoint_embed"):
        net.load_state_dict(used(state, 3))


def test_proposals_near_the_border_are_masked():
    masked, boxes = proposals((1, 64), torch.device("cpu"))
    assert masked[0, :, 0].nonzero()[:, 0].tolist() == [0, 63]  # centres 0.0078 and 0.9922
    torch.testing.assert_close(boxes[0, 1], torch.tensor([1.5 / 64, 0.5, 0.05, 0.05]))
    assert not boxes[0, 0].any()


@pytest.mark.gpu
@pytest.mark.parametrize("queries", [[], [3], [2, 0, 2, 5]])
@torch.inference_mode()
def test_masks_from_the_factors(queries):
    """The kernels runner multiplies only the kept queries and pastes in one launch: the masks of the full product."""
    from fastforks.detection.models.rfdetr.model import Kernels  # noqa: PLC0415

    gen = torch.Generator("cuda").manual_seed(3)
    rows = torch.randn(1, 6, 16, device="cuda", generator=gen).half()
    pixels = (
        torch.randn(1, 16, 9, 11, device="cuda", generator=gen).half().contiguous(memory_format=torch.channels_last)
    )
    runner = object.__new__(Kernels)
    runner.net = SimpleNamespace(segmentation_head=SimpleNamespace(bias=rows.new_tensor([0.25])))
    kept = torch.tensor(queries, device="cuda", dtype=torch.int64)
    got = runner._paste((rows, pixels), 0, kept, (67, 41))
    full = torch.einsum("bqc,bchw->bqhw", rows.double(), pixels.double())[0, kept][:, None] + 0.25
    want = torch.nn.functional.interpolate(full, size=(67, 41), mode="bilinear", align_corners=False)[:, 0]
    assert got.shape == want.shape
    assert got.dtype == torch.bool
    assert torch.equal(got | (want.abs() < 1e-5), (want > 0) | (want.abs() < 1e-5))
