"""RF-DETR COCO label mapping, threshold, detection cap and empty-output contracts without model weights."""

from types import SimpleNamespace

import pytest
import torch

from fastforks.detection.models.rfdetr.model import Portable, class_map
from fastforks.shared.rfdetr.net.models.postprocess import PostProcess


def _runner(monkeypatch, max_detections=100, *, masks=False):
    runner = object.__new__(Portable)
    runner.ctx = SimpleNamespace(params=SimpleNamespace(max_detections=max_detections, segmentation_head=masks))
    runner.postprocess = PostProcess(num_select=3)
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
    runner.postprocess = PostProcess(num_select=5)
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
    """Compare every public tensor to the full upstream resize, including exact threshold ties."""
    runner = _runner(monkeypatch, max_detections=27, masks=True)
    runner.postprocess = PostProcess(num_select=150)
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
    full = runner.postprocess(
        {k: v.float() for k, v in raw.items()}, target_sizes=torch.tensor([[31, 39]]), score_threshold=threshold
    )[0]
    labels = runner.ids[full["labels"]]
    keep = ((labels >= 0) & (full["scores"] > threshold)).nonzero()[:, 0][:27]
    got = runner(torch.zeros(1, 3, 31, 39), threshold)
    for name in ("scores", "boxes"):
        assert torch.equal(got[name], full[name][keep])
    assert torch.equal(got["labels"], labels[keep])
    assert torch.equal(got["masks"], full["masks"][keep, 0])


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


def _heads(transformer, d):
    transformer.enc_out_class_embed = torch.nn.ModuleList([torch.nn.Linear(d, 5)])
    transformer.enc_out_bbox_embed = torch.nn.ModuleList([torch.nn.Linear(d, 4)])
    return transformer.eval()


@pytest.mark.parametrize("batch", [1, 2])
@torch.inference_mode()
def test_export_path_without_positions_and_with_kept_proposals(batch):
    """The path of the CUDA graphs (no positions, one norm, proposals made once) equals upstream's eager forward."""
    from fastforks.shared.rfdetr.net.models.transformer import Transformer  # noqa: PLC0415 - optional transformers

    torch.manual_seed(5)
    net = _heads(
        Transformer(
            32, 4, 4, num_queries=9, num_decoder_layers=2, dim_feedforward=48, return_intermediate_dec=True,
            two_stage=True, num_feature_levels=1, dec_n_points=2, lite_refpoint_refine=True, bbox_reparam=True,
        ),
        32,
    )  # fmt: skip
    src, boxes, queries = torch.randn(batch, 32, 6, 7), torch.randn(9, 4) / 9, torch.randn(9, 32)
    masks = [torch.zeros(batch, 6, 7, dtype=torch.bool)]
    want = net([src], masks, [torch.randn_like(src)], boxes, queries)
    for module in net.modules():
        if hasattr(module, "export"):
            module.export()
    net.enable_cuda_graph_capture()
    for _ in range(2):  # made, then kept
        got = net([src], None, [None], boxes, queries)
        torch.testing.assert_close(got[0], want[0][-1])
        torch.testing.assert_close(got[1], want[1].reshape(got[1].shape))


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
