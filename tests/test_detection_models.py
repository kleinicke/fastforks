"""Detection family helpers (no weights) and behaviour with weights (skipped without them)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import PIL
import pytest
import torch
from PIL import Image

from fastforks import InputError, WeightsError, detection
from fastforks._core import registry
from fastforks.shared.pil_resize import pil_bicubic, pil_bilinear, resize_rgb_levels
from synth import image

if TYPE_CHECKING:
    from fastforks._core.cards import Mode

SIZES = [  # (h, w) -> (nh, nw): both pass orders, up / down scaling, the shortest-edge-800 resize of a 1297 x 840 image
    ((840, 1297), (800, 1235)),
    ((560, 168), (83, 142)),
    ((1465, 564), (1126, 617)),
    ((75, 42), (509, 372)),
    ((693, 142), (209, 70)),
    ((222, 571), (80, 165)),
    ((31, 40), (31, 97)),
    ((97, 40), (12, 40)),
]
RCNN = ["mask-rcnn-r50-fpn-3x-coco", "faster-rcnn-r50-fpn-3x-coco"]
RTDETR = ["rtdetrv2-s-coco", "rtdetrv2-m-coco", "rtdetrv2-ms-coco", "rtdetrv2-l-coco", "rtdetrv2-x-coco"]
DFINE = [
    "dfine-n-coco",
    "dfine-s-coco",
    "dfine-m-coco",
    "dfine-l-coco",
    "dfine-x-coco",
    *(f"dfine-{s}-obj2coco" for s in "smlx"),
]
PORTABLE_ONLY = ["detr-r50-coco", "detr-r101-coco", *RTDETR, *DFINE]  # no max backend
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


def _cuda(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("size", "out"), SIZES)
@pytest.mark.parametrize("cubic", [False, True], ids=["bilinear", "bicubic"])
def test_pil_resize_is_bit_exact(size: tuple[int, int], out: tuple[int, int], device: str, cubic: bool) -> None:  # noqa: FBT001 - parametrized
    _cuda(device)
    rgb = np.random.default_rng(sum(size + out)).integers(0, 256, (*size, 3), dtype=np.uint8)
    filt = Image.Resampling.BICUBIC if cubic else Image.Resampling.BILINEAR
    ref = Image.fromarray(rgb)
    (h, w), (nh, nw) = size, out
    if int(PIL.__version__.split(".")[0]) < 13 and h - nh > max(0, 2 * (w - nw)) and w != nw:
        ref = ref.resize((w, nh), filt)  # Pillow 13's pass order (vertical first) on older Pillow
    want = np.asarray(ref.resize(out[::-1], filt))
    got = (pil_bicubic if cubic else pil_bilinear)(torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device), out)
    byte = torch.from_numpy(rgb).permute(2, 0, 1).to(device)
    pair = torch.stack((byte, byte.flip(0)))
    original = pair.clone()
    levels = (pil_bicubic if cubic else pil_bilinear)(pair, out)
    assert torch.equal(levels, torch.cat((got, got.flip(1))))
    assert torch.equal(original, pair)
    assert got.dtype == levels.dtype == torch.float32
    np.testing.assert_array_equal(got[0].permute(1, 2, 0).cpu().numpy(), want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("channels", "dtype", "size"),
    [
        (64, torch.float16, (75, 101)),
        (64, torch.float16, (400, 667)),
        (3, torch.float16, (31, 40)),
        (64, torch.float32, (31, 40)),
    ],
)
def test_stem_max_pool_matches_pytorch(device: str, channels: int, dtype: torch.dtype, size: tuple[int, int]) -> None:
    """`Convs.max_pool` (3 / 2 / 1, the stems of DETR, R-CNN, RT-DETRv2): `fvm_conv` on CUDA fp16, exact."""
    _cuda(device)
    from fastforks.detection._convs import Convs, FusedConvs  # noqa: PLC0415

    gen = torch.Generator().manual_seed(channels + size[0])
    x = torch.randn(2, channels, *size, generator=gen).to(device, dtype).contiguous(memory_format=torch.channels_last)
    cv = object.__new__(FusedConvs) if device == "cuda" else Convs()  # only the pool: no conv libraries needed
    got = cv.max_pool(x, 3, 2, 1)
    assert got.dtype == dtype
    torch.testing.assert_close(got, torch.nn.functional.max_pool2d(x, 3, 2, 1), rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("size", [(480, 640), (1080, 1920), (600, 1333), (800, 1333), (800, 1100)])
@pytest.mark.parametrize("lib", [False, True])
def test_detr_kernels_input_matches_prepare(size: tuple[int, int], lib: object) -> None:
    """DETR kernels input (`detr_ops.prepare` + one normalising launch, or `torch_resize` from uint8 in one) = the
    portable `prepare` cast to float16."""
    _cuda("cuda")
    from types import SimpleNamespace  # noqa: PLC0415

    from fastforks.detection.models.detr.model import MEAN, STD, Kernels, prepare  # noqa: PLC0415
    from fastforks.kernels import torch_resize  # noqa: PLC0415

    runner = object.__new__(Kernels)
    runner.ctx = SimpleNamespace(params=SimpleNamespace(min_size=800, max_size=1333))  # ty: ignore[invalid-assignment]
    runner.dt, runner._resize = torch.float16, torch_resize if lib else None
    std = torch.tensor(STD, device="cuda")
    runner._affine = torch.cat((1 / std, -torch.tensor(MEAN, device="cuda") / std))
    gen = torch.Generator().manual_seed(size[0])
    levels = torch.randint(0, 256, (1, 3, *size), generator=gen, dtype=torch.uint8).cuda()
    img = levels / 255
    want = prepare(img, runner.ctx.params)
    got = runner._input(levels if lib else img)
    assert got.shape == want.shape
    if got.dtype == torch.float32:  # not resized on both axes: the portable step
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        return
    assert got.dtype == torch.float16
    assert got.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(got.float(), want, rtol=0, atol=4e-3)  # fp16 x / 255, then fp16 output rounding


@pytest.mark.gpu
@pytest.mark.parametrize("size", [(480, 640), (1080, 1920), (600, 1333), (800, 1333), (799, 1001)])
@pytest.mark.parametrize("lib", [False, True])
def test_rcnn_kernels_input_is_bit_exact(size: tuple[int, int], lib: object) -> None:
    """R-CNN kernels input (`detr_ops.prepare` rounded back to 0..255, BGR minus mean, padded; or `torch_resize` from
    uint8 in one launch) = portable, exactly."""
    _cuda("cuda")
    from types import SimpleNamespace  # noqa: PLC0415

    from fastforks.detection.models.rcnn.model import Kernels, prepare  # noqa: PLC0415
    from fastforks.kernels import torch_resize  # noqa: PLC0415

    runner = object.__new__(Kernels)
    p = SimpleNamespace(min_size=800, max_size=1333, size_divisibility=32)
    runner.ctx = SimpleNamespace(params=p)  # ty: ignore[invalid-assignment]
    runner.dt, runner.mf, runner._resize = torch.float16, torch.channels_last, torch_resize if lib else None
    gen = torch.Generator().manual_seed(size[0])
    levels = torch.randint(0, 256, (1, 3, *size), generator=gen, dtype=torch.uint8).cuda()
    img = levels / 255
    x, want_size = prepare(img, p)  # ty: ignore[invalid-argument-type]
    got, got_size = runner._network_input(levels if lib else img)
    assert got_size == want_size
    assert got.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(got, x.to(torch.float16), rtol=0, atol=0)


def _load(ref: str, device: str, mode: Mode, **options: object) -> detection.DetectionModel:
    card, variant = registry.resolve("detection", ref)
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"weights of {ref} not available locally: {e}")
    return detection.load(ref, mode=mode, device=device, **(options or {}))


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
@pytest.mark.parametrize("ref", [*RCNN, *PORTABLE_ONLY])
def test_no_detections(ref: str, device: str, mode: Mode) -> None:
    """No box above the threshold (a softmax score never exceeds 1): empty outputs of the right shapes, no crash."""
    _cuda(device)
    if mode == "kernels" and ref in PORTABLE_ONLY:
        pytest.skip("portable only")
    m = _load(ref, device, mode, score_threshold=1.0)
    for x in (image(), np.zeros((64, 96, 3), np.uint8)):
        r = m(x)
        assert isinstance(r, detection.DetectionResult)
        h, w = x.shape[:2]
        assert r.boxes.shape == (0, 4)
        assert r.scores.shape == (0,)
        assert r.labels is not None
        assert r.labels.shape == (0,)
        if "masks" in m.variant.outputs:
            assert r.masks is not None
            assert r.masks.shape == (0, h, w)
            assert r.masks.dtype == torch.bool
        else:
            assert r.masks is None


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.parametrize("ref", ["faster-rcnn-r50-fpn-3x-coco", "detr-r50-coco", "rtdetrv2-s-coco"])
def test_per_call_score_threshold_equals_the_load_option(ref: str) -> None:
    """`model(x, score_threshold=t)` gives the result of a model loaded with `score_threshold=t`."""
    m = _load(ref, "cpu", "portable")
    at = _load(ref, "cpu", "portable", score_threshold=0.5)
    x = image()
    default, high, loaded = m(x), m(x, score_threshold=0.5), at(x)
    assert isinstance(default, detection.DetectionResult)
    assert isinstance(high, detection.DetectionResult)
    assert isinstance(loaded, detection.DetectionResult)
    assert len(high) == len(loaded) <= len(default)
    torch.testing.assert_close(high.boxes, loaded.boxes)
    torch.testing.assert_close(high.scores, loaded.scores)
    assert bool((high.scores >= 0.5).all())
    assert high.options == loaded.options == {"score_threshold": 0.5}
    assert default.options == m.options
    for bad in (-0.1, float("nan"), "0.5", True):
        with pytest.raises(InputError, match="score_threshold"):
            m(x, score_threshold=bad)


def test_fold_frozen_bn_rejects_stray_norm_keys():
    from fastforks._core.errors import CheckpointMismatchError  # noqa: PLC0415
    from fastforks.detection.models.rcnn.net import fold_frozen_bn  # noqa: PLC0415

    sd = {f"c.norm.{n}": torch.ones(2) for n in ("weight", "bias", "running_mean", "running_var")}
    sd["c.weight"] = torch.ones(2, 1, 1, 1)
    assert set(fold_frozen_bn(sd)) == {"c.weight", "c.bias"}
    with pytest.raises(CheckpointMismatchError, match=r"c\.norm\.extra"):
        fold_frozen_bn({**sd, "c.norm.extra": torch.ones(2)})


def test_detr_resize_truncates_like_the_official_transform():
    from fastforks.detection.models.detr.model import resized_size  # noqa: PLC0415

    assert resized_size(480, 640, 800, 1333) == (800, 1066)  # int(800 * 640 / 480), not rounded
    assert resized_size(400, 1000, 800, 1333) == (533, 1332)  # the long side capped
    assert resized_size(800, 1200, 800, 1333) == (800, 1200)  # already the right size


def test_detr_class_map_is_the_80_coco_classes():
    from fastforks.detection.models.detr.model import class_map  # noqa: PLC0415

    ids = class_map(91)
    assert ids.shape == (91,)
    assert ids[ids >= 0].tolist() == list(range(80))
    assert ids[0] == ids[12] == ids[83] == -1
    assert ids[1] == 0
    assert ids[90] == 79  # toothbrush


def test_detr_fold_bn_merges_every_norm():
    from fastforks.detection.models.detr.net import Arch, Detr, fold_frozen_bn  # noqa: PLC0415

    net = Detr(Arch([1, 1, 1, 1], 32, 2, 1, 1, 64, 5, 91))
    sd = {}
    for n, c in net.backbone.named_modules():
        if isinstance(c, torch.nn.Conv2d):
            bn = f"{n[:-1]}1" if n.endswith("downsample.0") else n.replace("conv", "bn")
            sd[f"backbone.0.body.{n}.weight"] = c.weight.detach().clone()
            for k in ("weight", "bias", "running_mean", "running_var"):
                sd[f"backbone.0.body.{bn}.{k}"] = torch.rand(c.out_channels) + 0.5
    sd |= {n: p.detach() for n, p in net.named_parameters() if not n.startswith("backbone.")}
    out = fold_frozen_bn(sd)
    assert set(out) == {n for n, _ in net.named_parameters()}
    net.load_state_dict(out)


def test_rtdetrv2_fold_bn_merges_norms_and_repvgg_branches():
    import torch.nn.functional as F  # noqa: PLC0415

    from fastforks.detection.models.rtdetrv2.net import fold_bn  # noqa: PLC0415

    g = torch.Generator().manual_seed(0)
    c = 4
    sd = {"blk.bottlenecks.0.conv1.conv.weight": torch.randn(c, c, 3, 3, generator=g)}
    sd["blk.bottlenecks.0.conv2.conv.weight"] = torch.randn(c, c, 1, 1, generator=g)
    for n in ("conv1", "conv2"):
        for k, lo in (("weight", 0.5), ("bias", -1.0), ("running_mean", -1.0), ("running_var", 0.5)):
            sd[f"blk.bottlenecks.0.{n}.norm.{k}"] = torch.rand(c, generator=g) + lo
        sd[f"blk.bottlenecks.0.{n}.norm.num_batches_tracked"] = torch.tensor(7)
    sd["decoder.anchors"] = torch.zeros(1, 4, 4)
    out = fold_bn(sd)
    assert set(out) == {"blk.bottlenecks.0.conv.weight", "blk.bottlenecks.0.conv.bias"}
    x = torch.randn(1, c, 6, 5, generator=g)

    def branch(n, pad):
        y = F.conv2d(x, sd[f"blk.bottlenecks.0.{n}.conv.weight"], padding=pad)
        m, v = sd[f"blk.bottlenecks.0.{n}.norm.running_mean"], sd[f"blk.bottlenecks.0.{n}.norm.running_var"]
        w, b = sd[f"blk.bottlenecks.0.{n}.norm.weight"], sd[f"blk.bottlenecks.0.{n}.norm.bias"]
        return F.batch_norm(y, m, v, w, b, eps=1e-5)

    ref = branch("conv1", 1) + branch("conv2", 0)
    got = F.conv2d(x, out["blk.bottlenecks.0.conv.weight"], out["blk.bottlenecks.0.conv.bias"], padding=1)
    assert torch.allclose(got, ref, atol=1e-5)


def test_rtdetrv2_anchors_mark_the_border_cells_invalid():
    from fastforks.detection._rtdetr import anchors  # noqa: PLC0415

    # At width 100 the first and last centres (0.005 and 0.995) fall outside (0.01, 0.99).
    a, valid = anchors([(8, 100), (4, 4), (2, 2)], torch.device("cpu"))
    assert a.shape == (1, 820, 4)
    assert valid.shape == (1, 820, 1)
    first = valid[0, :800].reshape(8, 100)
    assert not first[:, [0, -1]].any()
    assert first[:, 1:-1].all()
    assert valid[0, 800:].all()
    assert torch.equal(torch.isfinite(a), valid.expand_as(a))
    assert torch.isposinf(a[~valid.expand_as(a)]).all()


def test_dfine_bins_and_distances():
    from fastforks.detection.models.dfine.net import BINS, UP, distance2bbox, weighting_function  # noqa: PLC0415

    for scale in (4.0, 8.0):
        w = weighting_function(scale)
        assert w.shape == (BINS + 1,)
        assert w[0] == -2 * UP * scale
        assert w[-1] == 2 * UP * scale
        assert w[BINS // 2] == 0
        assert torch.allclose(w, -w.flip(0))
        assert (w.diff() > 0).all()
        ref = torch.tensor([[0.5, 0.5, 0.2, 0.4]])
        assert torch.allclose(distance2bbox(ref, torch.zeros(1, 4), scale), ref)  # no distance: the reference box


def test_dfine_elan_zero_padded_channels_keep_the_output() -> None:
    """Kernels widen D-FINE-N's 21-channel ELAN branches to 24 with zero channels: the same block output."""
    from types import SimpleNamespace  # noqa: PLC0415

    from fastforks.detection.models.dfine.net import RepNcspElan4  # noqa: PLC0415

    torch.manual_seed(0)
    m = RepNcspElan4(32, SimpleNamespace(expansion=1.34, csp_blocks=2)).eval()  # c = 21, as D-FINE-N's 128 x 0.34
    for p in m.parameters():
        p.data.normal_(0, 0.1)
    x = torch.randn(1, 64, 6, 5)
    with torch.no_grad():
        want = m(x)
        m.pad_channels()
        got = m(x)
    assert m.conv2.conv.out_channels == 24
    assert m.conv4.conv.in_channels == 64 + 48
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_split_kept_takes_each_images_rows_in_query_order() -> None:
    from fastforks.detection._runner import split_kept  # noqa: PLC0415

    keep = torch.tensor([[True, False, True, True], [False, False, False, False], [False, True, False, True]])
    scores = torch.arange(12.0).view(3, 4)
    boxes = torch.arange(48.0).view(3, 4, 4)
    out = split_kept(keep, 2, scores=scores, boxes=boxes)
    assert [o["scores"].tolist() for o in out] == [[0.0, 2.0], [], [9.0, 11.0]]
    assert torch.equal(out[2]["boxes"], boxes[2, [1, 3]])
    one = split_kept(keep[:1], 5, scores=scores[:1])  # one image: the same rows
    assert one[0]["scores"].tolist() == [0.0, 2.0, 3.0]


@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("hw", [(1, 1), (3, 5), (25, 42)])
def test_upsample2x_equals_nearest_interpolate(hw: tuple[int, int], channels_last: bool) -> None:  # noqa: FBT001 - parametrized
    from fastforks.detection._convs import upsample2x  # noqa: PLC0415

    x = torch.randn(2, 16, *hw)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    y = upsample2x(x)
    assert torch.equal(y, torch.nn.functional.interpolate(x, scale_factor=2.0, mode="nearest"))
    if channels_last and hw != (1, 1):
        assert y.is_contiguous(memory_format=torch.channels_last)


@pytest.mark.gpu
@pytest.mark.parametrize("depthwise", [False, True])
@pytest.mark.parametrize(("k", "stride"), [(1, 1), (3, 1), (3, 2)])
def test_conv_silu_matches_conv_then_silu(depthwise: bool, k: int, stride: int) -> None:  # noqa: FBT001 - parametrized
    """`conv_silu` (dense and depthwise kernel; RT-DETR, D-FINE) = `silu(conv(x))` of the same convs in fp16."""
    _cuda("cuda")
    from fastforks.detection._convs import Convs, FusedConvs  # noqa: PLC0415
    from fastforks.kernels import cudnn_hacc  # noqa: PLC0415

    dev = torch.device("cuda")
    cv = FusedConvs(cudnn_hacc.load(dev), dev)
    torch.manual_seed(k + stride)
    conv = torch.nn.Conv2d(64, 64, k, stride, k // 2, groups=64 if depthwise else 1)
    conv = conv.to(dev, torch.float16, memory_format=torch.channels_last)  # as the runners prepare it
    x = torch.randn(1, 64, 37, 50, device=dev, dtype=torch.float16).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        got, want = cv.conv_silu(conv, x), Convs.conv_silu(cv, conv, x)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-3)


def test_conv_add_equals_conv_plus_residual() -> None:
    from fastforks.detection._convs import Convs  # noqa: PLC0415

    c = torch.nn.Conv2d(8, 16, 3, padding=1)
    x, res = torch.randn(1, 8, 6, 7), torch.randn(1, 16, 6, 7)
    with torch.no_grad():
        assert torch.equal(Convs().conv_add(c, x, res), c(x) + res)


@pytest.mark.parametrize("size", [(129, 19), (7, 81), (34, 11)])
def test_detector_resize_preserves_byte_levels(size: tuple[int, int]) -> None:
    raw = torch.arange(2 * 3 * 129 * 38).reshape(2, 3, 129, 38).to(torch.uint8)[..., ::2]
    normalized = raw.float() / 255
    expected = pil_bilinear((normalized * 255).round(), size)
    for image_batch in (raw, normalized):
        actual = resize_rgb_levels(image_batch, size)
        assert actual.dtype == torch.float32
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("cubic", [False, True])
def test_large_cpu_planes_match_single_thread(monkeypatch: pytest.MonkeyPatch, *, cubic: bool) -> None:
    g = torch.Generator().manual_seed(307)
    raw = torch.randint(256, (2, 1001, 1000, 3), dtype=torch.uint8, generator=g).permute(0, 3, 1, 2)
    resize = pil_bicubic if cubic else pil_bilinear
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    expected = resize(raw, (95, 37))
    monkeypatch.setattr(torch, "get_num_threads", lambda: 3)
    assert torch.equal(resize(raw, (95, 37)), expected)


@pytest.mark.parametrize("channels", [1, 2, 3, 4])
@pytest.mark.parametrize("cubic", [False, True])
def test_cpu_byte_resize_filters_each_channel_independently(channels: int, *, cubic: bool) -> None:
    rng = np.random.default_rng(channels)
    byte = torch.from_numpy(rng.integers(0, 256, (2, channels, 79, 117), np.uint8))[..., ::2]
    size = (13, 95)
    resize = pil_bicubic if cubic else pil_bilinear
    expected = resize(byte.float(), size)
    actual = resize(byte, size)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("budget", [1, 2000, 10_000_000])
def test_rcnn_cropped_masks_match_dense_grid(device: str, budget: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastforks.detection.models.rcnn import model as rcnn  # noqa: PLC0415

    _cuda(device)
    monkeypatch.setattr(rcnn, "_CROP_PIXELS", budget)
    generator = torch.Generator().manual_seed(4103)
    h, w = 67, 117
    boxes = torch.rand(41, 2, 2, generator=generator).sort(1).values.mul_(torch.tensor([w, h])).flatten(1)
    boxes[:5] = torch.tensor([[0, 0, w, h], [0.5, 1, w - 0.5, h], [1, 2, 1.01, 2.2], [31, 1, 32, h], [39, 65, w, h]])
    boxes = boxes.to(device)
    probs = torch.rand(len(boxes), 1, 28, 28, generator=generator).to(device)
    probs[:5] = 1
    probs[5] = 0.5
    expected = rcnn._paste(probs, boxes, h, w, skip_empty=False)[0] >= 0.5
    got = torch.zeros_like(expected)
    rcnn._paste_crops(probs, boxes, got)
    assert torch.equal(got, expected)
    if device == "cuda":
        monkeypatch.setattr(rcnn, "_DENSE_PIXELS", 1)
        assert torch.equal(rcnn.paste_masks(probs, boxes, (h, w)), expected)
    assert rcnn.paste_masks(probs[:0], boxes[:0], (h, w)).shape == (0, h, w)


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("limit", [1, 5, 100])
def test_rank_kept_indexes_the_original_queries(stable: bool, limit: int) -> None:  # noqa: FBT001 - parametrized
    from fastforks.detection._runner import rank_kept  # noqa: PLC0415

    scores = torch.tensor([0.3, 0.9, 0.6, 0.6, 0.5, 0.6] * 8)
    rows = torch.arange(scores.numel())
    for keep in (scores > 1, rows % 3 != 1, scores > 0):
        values, order = scores[keep].sort(descending=True, stable=stable)
        actual, indices = rank_kept(scores, keep, limit, stable=stable)
        assert torch.equal(actual, values[:limit])
        assert torch.equal(indices, rows[keep][order][:limit])
