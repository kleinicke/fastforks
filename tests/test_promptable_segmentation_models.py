"""SAM 3 exemplar boxes with weights (skipped without them): box padding is exact, kernels graph cache per bucket."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch

from fastforks import BackendUnavailableError, WeightsError, promptable_segmentation
from fastforks._core import registry
from fastforks.promptable_segmentation.models.insid3 import model as insid3
from fastforks.promptable_segmentation.models.sam3.model import BOX_BUCKET, Kernels, Portable, exemplars
from synth import image

if TYPE_CHECKING:
    from fastforks._core.cards import Mode

IMAGE = image(240, 320, seed=3)  # fixed: any texture; the tests compare two paths on one image
TEXT = "coin"


def _load(
    mode: Mode, device: str, *, cuda_graphs: bool = True, stream: bool = False, ref: str = "sam3"
) -> promptable_segmentation.ConceptSegmentationModel:
    card, variant = registry.resolve("promptable_segmentation", ref)
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"{ref}: gated weights not available locally: {e}")
    try:
        model = promptable_segmentation.load(ref, mode=mode, device=device, cuda_graphs=cuda_graphs, stream=stream)
    except BackendUnavailableError as e:
        pytest.skip(f"{ref} {mode}: {e}")
    assert isinstance(model, promptable_segmentation.ConceptSegmentationModel)
    return model


def _boxes(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`n` normalised boxes (fractional, some past the image border) and labels with a negative every third box."""
    g = torch.Generator().manual_seed(n)
    xy = torch.rand((n, 2), generator=g) * 1.1 - 0.05
    wh = torch.rand((n, 2), generator=g) * 0.3 + 0.01
    return torch.cat([xy, xy + wh], 1), (torch.arange(n) % 3 != 2).long()


@pytest.mark.slow
@pytest.mark.model
def test_box_padding_is_exact_on_cpu():
    """Padded exemplar boxes (as in the kernels CUDA graphs) give the unpadded result in float32: the mask is exact.

    Also the eager path of more than `BOX_BUCKET` boxes (padded here to twice the bucket).
    """
    m = _load("portable", "cpu")
    r = cast("Portable", m._runner)
    emb = m.get_image_embeddings(IMAGE)
    fpn = [emb.features[f"fpn{i}"] for i in range(3)]
    ids = torch.tensor([r.tokenizer(TEXT)])
    cpu = torch.device("cpu")
    for n, pad in ((3, BOX_BUCKET), (BOX_BUCKET + 4, 2 * BOX_BUCKET)):
        boxes, labels = _boxes(n)
        with m._session():
            plain = r.concept(ids, fpn, ex=exemplars(boxes, labels, cpu))
            padded = r.concept(ids, fpn, ex=exemplars(boxes, labels, cpu, pad))
        # bounds ~5x the float32 summation-order noise (the same boxes reordered: scores 1.3e-6, boxes 1.3e-5, mask
        # logits up to |94| 3.2e-3 max / 2e-5 mean); unmasked padding moves scores by far more
        for k, atol in (("scores", 1e-5), ("boxes", 5e-5), ("pred_masks", 1.5e-2)):
            torch.testing.assert_close(padded[k], plain[k], rtol=0, atol=atol, msg=f"{n} boxes: {k}")
        assert float((padded["pred_masks"] - plain["pred_masks"]).abs().mean()) < 1e-4


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_kernels_graph_cache_per_bucket():
    """One graph per (token bucket, box bucket), reused across bucket switches; > `BOX_BUCKET` boxes run eagerly."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    m = _load("kernels", "cuda")
    r = cast("Kernels", m._runner)
    emb = m.get_image_embeddings(IMAGE)
    h, w = emb.image_size
    scale = torch.tensor([w, h, w, h])
    graphs = r.cache.graphs

    def twice(*args, **kwargs) -> None:  # a key is captured on its second call
        m(emb, *args, **kwargs)
        m(emb, *args, **kwargs)

    twice(text=TEXT)
    assert set(graphs) == {(8, 0)}
    text_only = graphs[8, 0]
    with m._session():
        features = dict(emb.features)
        raw = r.segment_concept(features, TEXT)
        for threshold in (0.0, 0.5, 1.0):
            expected = r.select_concepts(raw, threshold)
            got = r.selected_concepts(features, TEXT, None, None, threshold=threshold)
            for key in expected:
                torch.testing.assert_close(got[key], expected[key], rtol=0, atol=0)
    del raw, expected, got
    one, _ = _boxes(1)
    twice(input_boxes=one * scale)
    assert set(graphs) == {(8, 0), (8, BOX_BUCKET)}
    boxed = graphs[8, BOX_BUCKET]
    # ids and padding are per-key; the three large image feature buffers are shared.
    for i in (2, 3, 4):
        assert boxed[1][i].data_ptr() == text_only[1][i].data_ptr()
    five, five_labels = _boxes(5)
    twice(text=TEXT, input_boxes=five * scale, input_boxes_labels=five_labels)  # same bucket: no new capture
    many, many_labels = _boxes(BOX_BUCKET + 1)
    with m._session():
        out = r.segment_concept(dict(emb.features), TEXT, many, many_labels)  # eager, no graph
    assert set(graphs) == {(8, 0), (8, BOX_BUCKET)}
    assert all(bool(v.isfinite().all()) for v in out.values())
    assert out["scores"].shape == (200,)  # fixed: the DETR queries
    twice(text=TEXT)  # back to text only: the first graph
    assert graphs[8, 0] is text_only
    assert graphs[8, BOX_BUCKET] is boxed
    twice(text="a yellow school bus with a long black roof rack", input_boxes=one * scale)
    assert set(graphs) == {(16, BOX_BUCKET)}  # a shape >= 2x larger than every held graph frees them
    m.release_graphs()
    assert not graphs
    twice(text=TEXT)
    assert set(graphs) == {(8, 0)}


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["portable", "kernels"])
def test_sam3_fresh_image_defers_fine_levels(mode, monkeypatch):
    """Eager calls use the two fine pyramid levels only after a score survives."""
    model = _load(mode, "cuda", cuda_graphs=False)
    runner = cast("Portable | Kernels", model._runner)
    assert runner.direct_concepts
    original = runner._detection_level
    calls = []

    def level(trunk, index):
        calls.append(index)
        return original(trunk, index)

    monkeypatch.setattr(runner, "_detection_level", level)
    empty = model(IMAGE, text=TEXT, score_threshold=1.0)
    assert calls == [-1]
    assert empty.masks.shape == (0, *IMAGE.shape[:2])
    calls.clear()
    kwargs = {"text": TEXT, "input_boxes": [[12, 14, 127, 154]], "score_threshold": 1e-8}
    actual = model(IMAGE, **kwargs)
    assert len(actual.scores) > 0
    assert calls == [-1, 0, 1]
    calls.clear()
    with monkeypatch.context() as patch:
        patch.setattr(type(runner), "direct_concepts", False)
        expected = model(IMAGE, **kwargs)
    for field in ("scores", "boxes", "masks", "pred_masks"):
        assert torch.equal(getattr(actual, field), getattr(expected, field))
    logits = actual.pred_masks
    assert logits is not None
    resized = torch.nn.functional.interpolate(logits[:, None], IMAGE.shape[:2], mode="bilinear")[:, 0]
    assert (actual.masks == (resized > 0)).float().mean() > 0.999
    assert torch.equal(actual[1].pred_masks, logits[1:2])
    emb = model.get_image_embeddings(IMAGE)
    model(emb, text=TEXT)
    model(IMAGE, text=TEXT, score_threshold=0)
    assert not calls


@pytest.mark.model
@pytest.mark.gpu
def test_sam3_portable_skips_masks_for_empty_selection(monkeypatch):
    """An empty score selection skips decoding while surviving queries still get their masks."""
    m = _load("portable", "cuda")
    emb = m.get_image_embeddings(IMAGE)
    decoder = cast("Portable", m._runner).net.mask_decoder
    original = decoder.forward
    calls = 0

    def count_masks(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(decoder, "forward", count_masks)
    empty = m(emb, text=TEXT, score_threshold=1.0)
    assert calls == 0
    assert empty.scores.shape == (0,)
    assert empty.boxes.shape == (0, 4)
    assert empty.masks.shape == (0, *IMAGE.shape[:2])

    full = m(emb, text=TEXT, score_threshold=0.0)
    assert calls == 1
    assert 0 < len(full.scores) == len(full.masks)


@pytest.mark.model
@pytest.mark.gpu
def test_sam3_can_disable_graph_capture(monkeypatch):
    """Repeated prompts stay eager when the caller disables the graph pool."""
    m = _load("kernels", "cuda", cuda_graphs=False)
    r = cast("Kernels", m._runner)
    emb = m.get_image_embeddings(IMAGE)

    def unexpected_capture(*_args, **_kwargs):
        pytest.fail("disabled graph cache received a request")

    monkeypatch.setattr(r.cache, "run", unexpected_capture)
    encoded = []
    encode = r._encode_text

    def counted(prompt):
        encoded.append(prompt)
        return encode(prompt)

    monkeypatch.setattr(r, "_encode_text", counted)
    results = [m(emb, text=TEXT) for _ in range(2)]
    assert encoded == [TEXT]
    assert not r.cache.graphs
    torch.testing.assert_close(results[0].masks, results[1].masks, rtol=0, atol=0)
    m.release_graphs()


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_kernels_graphs_from_two_streams():
    """Two threads, each on its own stream, replaying the shared graph buffers = the sequential results.

    The lock only orders the host; the next stream must wait for the previous call's replay and copy-out on the GPU."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    m = _load("kernels", "cuda")
    r = cast("Kernels", m._runner)
    embs = [m.get_image_embeddings(image(240, 320, seed=s)) for s in (3, 4)]
    feats = [dict(e.features) for e in embs]
    texts = (TEXT, "a red car")
    boxes = (None, _boxes(2)[0])  # distinct graphs writing the same image-feature buffers

    def segment(i: int) -> dict[str, torch.Tensor]:
        return r.segment_concept(feats[i], texts[i], boxes[i])

    def request_both() -> list[dict[str, torch.Tensor]]:
        with m._session():
            return [segment(i) for i in range(2)]

    # A bucket stays eager throughout its first logical request. Warm both across requests before comparing replays.
    request_both()
    request_both()
    assert set(r.cache.graphs) == {(8, 0), (8, BOX_BUCKET)}

    want = request_both()
    torch.cuda.synchronize()
    got: list[list[dict[str, torch.Tensor]]] = [[], []]
    start = threading.Barrier(2)

    def work(i: int) -> None:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.default_stream())
        start.wait()
        with torch.inference_mode(), torch.cuda.stream(stream), m._session():  # admission is per thread (ContextVar)
            got[i] += [segment(i) for _ in range(12)]
        stream.synchronize()

    threads = [threading.Thread(target=work, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    for i in range(2):
        assert len(got[i]) == 12
        for out in got[i]:
            for k in ("scores", "boxes", "pred_masks"):
                torch.testing.assert_close(out[k], want[i][k], rtol=0, atol=0, msg=f"call {i}: {k}")


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize("mode", ["portable", "kernels"])
def test_streamed_sam3_reuses_frame_for_subsequent_prompts(mode: Mode, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastforks.shared.host_blocks import HostBlocks  # noqa: PLC0415

    m = _load(mode, "cuda", cuda_graphs=False, stream=True)
    uploaded: list[int] = []
    original = HostBlocks._upload

    def count(bank: HostBlocks, i: int, j: int) -> None:
        uploaded.append(bank.sizes[i])
        original(bank, i, j)

    monkeypatch.setattr(HostBlocks, "_upload", count)
    emb = m.get_image_embeddings(IMAGE)
    assert len(uploaded) == 32
    m(emb, text=TEXT)
    m(emb, input_boxes=[[4, 5, 30, 40]])
    assert len(uploaded) == 32 + 2 * 24  # the text layers, once per new text ("visual" for the box)
    m(emb, text=TEXT)
    m(emb, input_boxes=[[4, 5, 30, 40]])
    assert len(uploaded) == 32 + 2 * 24


@pytest.mark.parametrize("seed", [0, 1])
def test_insid3_linkage_host_tail_matches_device_rounds(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    """INSID3's average linkage gives the same labels with its small rounds in numpy as all in torch (ties included)."""
    gen = torch.Generator().manual_seed(seed)
    centres = torch.randn(12, 32, generator=gen)
    x = centres[torch.randint(0, 12, (600,), generator=gen)] + 0.6 * torch.randn(600, 32, generator=gen)
    x[500:] = x[:100]  # duplicated points: tied distances
    x = torch.nn.functional.normalize(x, dim=1)
    labels = {}
    for tail in (0, 10**9, 128):
        monkeypatch.setattr(insid3, "HOST_TAIL", tail)
        labels[tail] = insid3.average_linkage(x, 0.4)
    assert int(labels[0].max()) > 1
    assert torch.equal(labels[0], labels[10**9])
    assert torch.equal(labels[0], labels[128])


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["portable", "kernels"])
def test_sam3_reusable_geometry_and_selected_masks(mode: Mode, monkeypatch):
    model = _load(mode, "cuda", cuda_graphs=False)
    runner = cast("Kernels | Portable", model._runner)
    emb = model.get_image_embeddings(IMAGE)
    features = dict(emb.features)
    plain = {k: v for k, v in features.items() if k.startswith("fpn")}
    assert features["first_image"].shape == (1, 72 * 72, 256)
    assert features["first_image"].dtype == torch.float16
    assert features["text_geometry"].shape == (1, 1, 256)
    with model._session():
        for boxes in (None, _boxes(2)[0]):
            all_queries = runner.segment_concept(plain, TEXT, boxes)
            cached = runner.segment_concept(features, TEXT, boxes)
            torch.testing.assert_close(cached, all_queries, rtol=0, atol=0)
            threshold = all_queries["scores"].median().item()
            expected = runner.select_concepts(all_queries, threshold)
            with monkeypatch.context() as patch:
                patch.setattr(torch, "nonzero", lambda *_: pytest.fail("already filtered by the CUDA detector"))
                actual = runner.selected_concepts(features, TEXT, boxes, None, threshold=threshold)
            for key in ("scores", "boxes"):
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            assert torch.equal(actual["pred_masks"] > 0, expected["pred_masks"] > 0)


@pytest.mark.model
@pytest.mark.gpu
def test_sam3_batched_embedding_geometry():
    """Each image in a batch owns its no-box embedding, including after indexing."""
    model = _load("kernels", "cuda", cuda_graphs=False)
    images = [IMAGE, image(240, 320, seed=7)]
    batched = model.get_image_embeddings(np.stack(images))
    assert len(batched) == len(images)
    for i, pixels in enumerate(images):
        single = model.get_image_embeddings(pixels)
        for key in ("fpn2", "text_geometry", "first_image"):
            torch.testing.assert_close(batched[i].features[key], single.features[key], atol=0, rtol=0)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize("ref", ["sam-vit-b", "sam-hq-vit-b", "sam2.1-hiera-tiny", "efficientvit-sam-l0"])
def test_many_prompts_need_the_memory_of_one_group(ref: str) -> None:
    """Prompts past `prompt_batch` add only their results to the peak, and get the masks they get in smaller calls."""
    m = promptable_segmentation.load(ref, device="cuda")
    size = m._runner.prompt_batch
    xy = torch.rand((4 * size, 2), generator=torch.Generator().manual_seed(0)) * 150
    boxes = torch.cat([xy, xy + 60], 1)
    emb = m.get_image_embeddings(IMAGE)

    def run(part: torch.Tensor) -> tuple[promptable_segmentation.PromptableSegmentationResult, int, int]:
        m(emb, input_boxes=part)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = m(emb, input_boxes=part)
        kept = sum(t.nbytes for t in (out.masks, out.iou_scores, out.pred_masks))
        return out, torch.cuda.max_memory_allocated() - base, kept

    first, one, _ = run(boxes[:size])
    out, peak, kept = run(boxes)
    assert torch.equal(out.masks[:size], first.masks)
    assert peak < one + 4 * kept


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize("ref", ["sam-vit-b", "sam-hq-vit-b", "sam2.1-hiera-tiny", "efficientvit-sam-xl0"])
def test_many_prompts_give_the_masks_of_few(ref: str) -> None:
    """More than four prompts run another decoder than the CUDA graphs of up to four."""
    m = promptable_segmentation.load(ref, device="cuda")
    xy = torch.rand((32, 2), generator=torch.Generator().manual_seed(0)) * 150
    boxes = torch.cat([xy, xy + 60], 1)
    emb = m.get_image_embeddings(IMAGE)
    many, few = m(emb, input_boxes=boxes), [m(emb, input_boxes=part) for part in boxes.split(4)]
    a, b = many.masks, torch.cat([r.masks for r in few])
    iou = (a & b).sum((-2, -1)) / (a | b).sum((-2, -1)).clamp(min=1)
    assert iou.mean() > 0.99  # SAM ViT-B with its transformer in float16: 0.95
    torch.testing.assert_close(many.iou_scores, torch.cat([r.iou_scores for r in few]), atol=0.01, rtol=0)


DISCS = ((100, 100), (320, 180), (540, 110))  # fixed: centres (x, y) of the three objects of `_discs`


def _discs() -> tuple[np.ndarray, torch.Tensor]:
    """A wide image (SAM pads it) with three discs on a plain ground, and their masks."""
    pixels = np.full((300, 640, 3), 40, np.uint8)
    y, x = np.mgrid[:300, :640]
    masks = np.stack([(x - cx) ** 2 + (y - cy) ** 2 < 50**2 for cx, cy in DISCS])
    for mask, colour in zip(masks, ((220, 40, 40), (40, 200, 60), (60, 90, 230)), strict=True):
        pixels[mask] = colour
    return pixels, torch.from_numpy(masks).cuda()


def _iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a & b).sum((-2, -1)) / (a | b).sum((-2, -1)).clamp(min=1)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize("mode", ["portable", "kernels"])
@pytest.mark.parametrize("ref", ["sam3", "sam3.1"])
def test_sam3_clicks(ref: str, mode: Mode) -> None:
    """A click on an image finds the object, as in the first frame of a video; text on the embedding is untouched."""
    m = _load(mode, "cuda", ref=ref)
    pixels, discs = _discs()
    emb = m.get_image_embeddings(pixels)
    m(emb, text="circle")  # kernels: the first call runs without the CUDA graph of the later ones (other rounding)
    before = m(emb, text="circle", score_threshold=0)
    points, labels = [[[float(x), float(y)]] for x, y in DISCS], [[1]] * 3
    r = m(emb, input_points=points, input_labels=labels)
    assert r.masks.shape == (3, 3, 300, 640)
    best = torch.arange(3), r.iou_scores.argmax(1)
    assert _iou(r.masks[best], discs).min() > 0.95
    clip = m.video([pixels], input_points=points, input_labels=labels)  # returned on the CPU
    assert _iou(clip.masks[0].cuda(), r.masks[best]).min() > 0.95
    again = m(emb, input_masks=r.pred_masks[best][:, None], multimask_output=False)  # a mask alone
    assert _iou(again.masks[:, 0], discs).min() > 0.95
    after = m(emb, text="circle", score_threshold=0)
    for name in ("boxes", "scores", "masks"):
        assert torch.equal(getattr(before, name), getattr(after, name))


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize(
    "ref",
    ["sam-vit-b", "sam-hq-vit-b", "mobile-sam", "efficientvit-sam-l0", "sam2.1-hiera-tiny", "edgetam", "sam3"],
)
def test_generate_masks(ref: str) -> None:
    """The three objects are found, with little else, and the boxes fit the masks."""
    pixels, discs = _discs()
    m = _load("kernels", "cuda", ref=ref) if ref == "sam3" else promptable_segmentation.load(ref, device="cuda")
    r = m.generate_masks(pixels)
    assert r.masks is not None
    assert 3 <= len(r) <= 12
    assert _iou(discs[:, None], r.masks[None]).amax(1).min() > 0.95
    assert (r.scores.diff() <= 0).all()
    x0, y0, x1, y1 = (int(v) for v in r.boxes[0])
    assert r.masks[0].sum() == r.masks[0, y0:y1, x0:x1].sum()
