"""PP-OCRv5 and the shared OCR steps: card, components, box lines, crops, CTC, float16 neck scaling, bench page."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
import torch

from fastforks._core import registry
from fastforks.ocr import _crop, _db, _host, _runner
from fastforks.ocr._api import text_page
from fastforks.ocr.models.ppocrv5.model import fold_affine, fold_head_bn, fvm_conv_bns, fvm_rep_layers
from fastforks.ocr.models.ppocrv5.net import Detector, Recognizer, heads
from fastforks.ocr.models.ppocrv5.net.heads import DBHead
from fastforks.ocr.models.ppocrv5.net.layers import LearnableAffineBlock, up


def test_card() -> None:
    cards = {v.id: c for c, v in registry.cards("ocr").values() if c.family == "ppocrv5"}
    assert sorted(cards) == ["ppocrv5-mobile", "ppocrv5-server"]
    assert cards["ppocrv5-server"].licence.code == "Apache-2.0"
    assert cards["ppocrv5-server"].options["box_threshold"] == 0.6


def test_components_label_order_and_empty_map() -> None:
    mask = torch.zeros(6, 8, dtype=torch.bool)
    mask[1:3, 5:7] = True  # first in raster order
    mask[2, 1] = mask[3, 2] = mask[4, 1:4] = True  # 8-connected (diagonal step)
    rows = [tuple(map(list, c)) for c in _runner.components(mask)]
    assert rows == [([1, 2], [5, 5], [6, 6]), ([2, 3, 4], [1, 2, 1], [1, 2, 3])]
    assert _runner.components(torch.zeros(4, 4, dtype=torch.bool)) == []


def _flood_rows(mask: np.ndarray) -> list[tuple[list[int], list[int], list[int]]]:
    """Reference: 8-connected flood fill in raster order of the first pixel, rows as `components` gives them."""
    seen, out = np.zeros_like(mask), []
    h, w = mask.shape
    for y0, x0 in zip(*np.nonzero(mask), strict=True):
        if seen[y0, x0]:
            continue
        stack, pix = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            pix.append((y, x))
            for yy in range(max(y - 1, 0), min(y + 2, h)):
                for xx in range(max(x - 1, 0), min(x + 2, w)):
                    if mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        rows = sorted({y for y, _ in pix})
        lo = [min(x for y, x in pix if y == r) for r in rows]
        hi = [max(x for y, x in pix if y == r) for r in rows]
        out.append((rows, lo, hi))
    return out


def test_components_match_flood_fill_on_random_and_spiral_maps() -> None:
    rng = np.random.default_rng(0)
    spiral = np.zeros((21, 21), bool)  # one long winding component: many rounds for plain label propagation
    y0, x0, y1, x1 = 0, 0, 20, 20
    while y0 <= y1 and x0 <= x1:
        spiral[y0, x0 : x1 + 1] = spiral[y0 : y1 + 1, x1] = spiral[y1, x0 : x1 + 1] = True
        spiral[y0 + 2 : y1 + 1, x0] = True
        y0, x0, y1, x1 = y0 + 2, x0 + 2, y1 - 2, x1 - 2
    narrow = [rng.random(shape) < 0.5 for shape in ((1, 30), (30, 1), (1, 1))]
    for mask in [spiral, *(rng.random((24, 40)) < p for p in (0.0, 0.3, 0.5, 0.6, 1.0)), *narrow]:
        want = _flood_rows(mask)
        for got in (_runner.components(torch.from_numpy(mask)), _host.components(mask)):
            assert [tuple(map(list, c)) for c in got] == want
    assert _host.components(np.zeros((0, 5), bool)) == _host.components(np.zeros((5, 0), bool)) == []


def _tilted_rows(rng: np.random.Generator) -> _db.Rows:
    """The pixel rows of a random turned rectangle, a few of its ends frayed."""
    w, h, a = rng.uniform(1, 90), rng.uniform(1, 25), rng.uniform(-np.pi, np.pi)
    yy, xx = np.mgrid[-60:61, -60:61]
    inside = (abs(xx * np.cos(a) + yy * np.sin(a)) <= w / 2) & (abs(yy * np.cos(a) - xx * np.sin(a)) <= h / 2)
    y = np.flatnonzero(inside.any(1))
    x0, x1 = inside[y].argmax(1), 120 - inside[y][:, ::-1].argmax(1)
    fray = rng.integers(0, 3, (2, len(y))) * (rng.random((2, len(y))) < 0.2)
    return y, x0 - fray[0], x1 + fray[1]


def test_boxes_of_all_components_are_the_ones_of_each() -> None:
    """The page-wide hulls, offsets and rectangles against the step-by-step ones, bit for bit."""
    rng = np.random.default_rng(0)
    comps = [_tilted_rows(rng) for _ in range(400)]
    comps += [(np.arange(n), np.full(n, 3), np.full(n, 3 + m)) for n, m in ((1, 0), (1, 5), (7, 0), (2, 1))]
    rect = _db.min_area_rect([_db._component_hull(c) for c in comps])
    np.testing.assert_array_equal(_db._component_rects(comps), rect)
    quads = np.concatenate(
        [_db.mini_boxes(rect)[0].astype(np.int64), rng.integers(0, 40, (200, 4, 2))]  # crossed, flat, reflex ones too
    )
    x, y = quads[..., 0], quads[..., 1]
    quads = quads[(x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(1) != 0]
    delta = rng.uniform(0.6, 30, len(quads))
    grown = [
        _db._union_hull(_db.offset_round([(a, b) for a, b in q], d)) for q, d in zip(quads.tolist(), delta, strict=True)
    ]
    np.testing.assert_array_equal(_db._grown_rects(quads, delta), _db.min_area_rect(grown))


def test_short_lines_are_read_together() -> None:
    """`rec_groups` keeps upstream's order and padded width of every line and joins its batches of one width."""
    rng = np.random.default_rng(0)
    shapes = [(int(h), int(w)) for h, w in zip(rng.integers(8, 60, 200), rng.integers(8, 900, 200), strict=True)]
    order = sorted(range(200), key=lambda i: shapes[i][1] / shapes[i][0])
    want = []
    for start in range(0, 200, 6):
        sizes = [_runner.rec_width(*shapes[i]) for i in order[start : start + 6]]
        want += [(i, w, max(p for _, p in sizes)) for i, (w, _) in zip(order[start : start + 6], sizes, strict=True)]
    groups = list(_runner.rec_groups(shapes, 6, _runner.REC_BATCH_WIDTH))
    assert [(i, w, width) for ids, widths, width in groups for i, w in zip(ids, widths, strict=True)] == want
    assert all(len(ids) <= 6 or len(ids) * width <= _runner.REC_BATCH_WIDTH for ids, _, width in groups)
    assert max(len(ids) for ids, _, _ in groups) == _runner.REC_BATCH_WIDTH // _runner.REC_WIDTH
    assert list(_runner.rec_groups([], 6)) == []


def test_cubic_table_rows_sum_to_one() -> None:
    tab = _crop._cubic_table().astype(np.int64)
    assert (tab.sum(1) == 1 << 15).all()
    # integer positions: OpenCV saturates 2^15 to 32767 and puts the missing 1 on tap (2, 2)
    assert tab[0].tolist() == [0] * 5 + [(1 << 15) - 1] + [0] * 4 + [1] + [0] * 5


def test_axis_aligned_crop_is_the_pixels() -> None:
    img = torch.from_numpy(np.random.default_rng(0).integers(0, 256, (3, 20, 30), dtype=np.uint8))
    src = np.array([[[4, 3], [21, 3], [21, 12], [4, 12]]], np.float32)
    (crop,) = _crop.crop_quads(img, src, [(9, 17)])
    torch.testing.assert_close(crop, img[:, 3:12, 4:21], rtol=0, atol=0)


def test_ctc_decode_merges_repeats_and_drops_blanks() -> None:
    k = torch.tensor([[1, 1, 0, 1, 2, 2, 0, 0]])
    probs = torch.nn.functional.one_hot(k, 3).float() * 0.5 + 0.1
    texts, scores = _runner.ctc_decode(probs, ["", "a", "b"])
    assert texts == ["aab"]
    np.testing.assert_allclose(scores, [0.6])
    assert _runner.ctc_decode(torch.zeros(1, 3, 3).index_fill_(2, torch.tensor([0]), 1), ["", "a", "b"])[0] == [""]


@pytest.mark.slow
def test_scale_neck_keeps_the_map() -> None:
    """The float16 rescaling of the server neck is the same function (float32, random weights and BN statistics)."""
    torch.manual_seed(0)
    net = Detector(server=True).eval()
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2)
    x = torch.randn(1, 3, 64, 96)
    with torch.no_grad():
        want = net(x)
        net.scale_neck(256.0)
        got = net(x)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


@pytest.mark.parametrize("kind", ["det", "rec"])
def test_fold_affine_keeps_the_output(kind: str) -> None:
    """The mobile networks with their affine blocks folded into the convs: the same function (float32)."""
    torch.manual_seed(0)
    net = (Detector(server=False) if kind == "det" else Recognizer(server=False, classes=11)).eval()
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.5, 0.5)
                m.running_var.uniform_(0.5, 2)
            for name in ("scale", "bias"):  # the learnable affine blocks: 1 and 0 at init
                t = getattr(m, name, None)
                if isinstance(t, torch.nn.Parameter) and t.numel() == 1:
                    t.uniform_(0.5, 1.5) if name == "scale" else t.uniform_(-0.5, 0.5)
        x = torch.randn(2, 3, 48, 96) if kind == "rec" else torch.randn(1, 3, 64, 96)
        want = net(x)
        fold_affine(net)
        got = net(x)
    folded = [m.consts == (1.0, 0.0) for m in net.modules() if isinstance(m, LearnableAffineBlock)]
    assert sum(folded) > len(folded) / 2  # every `lab`, and the depthwise `act_lab`s before a 1 x 1 conv
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["det", "rec"])
def test_fvm_rep_layers_keep_the_output(kind: str) -> None:
    """The folded mobile networks with their rep layers on fvm_conv: the float16 output of the PyTorch layers."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    net = (Detector(server=False) if kind == "det" else Recognizer(server=False, classes=11)).eval()
    with torch.no_grad():
        for m in net.modules():
            for name in ("scale", "bias"):
                t = getattr(m, name, None)
                if isinstance(t, torch.nn.Parameter) and t.numel() == 1:
                    t.uniform_(0.5, 1.5) if name == "scale" else t.uniform_(-0.5, 0.5)
        fold_affine(net)
        net = net.cuda().half()
        # odd widths: the recogniser's (2, 1) / (1, 2) strides and the detector's stride-2 layers at their borders
        x = (torch.randn(3, 3, 48, 200) if kind == "rec" else torch.randn(1, 3, 96, 160)).cuda().half()
        want = net(x)
        fvm_rep_layers(net)
        got = net(x)
    assert not any(type(m).__name__ == "_RepLayer" for m in net.modules())
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["det", "rec"])
def test_fvm_conv_bns_keep_the_output(kind: str) -> None:
    """The server networks with their ConvBN layers (and HGNet blocks) on fvm_conv: the float16 PyTorch output."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    net = (Detector(server=True) if kind == "det" else Recognizer(server=True, classes=11)).eval()
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.2, 0.2)
                m.running_var.uniform_(0.5, 2.0)
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.2, 0.2)
        net = net.cuda().half().to(memory_format=torch.channels_last)
        x = (torch.randn(2, 3, 48, 136) if kind == "rec" else torch.randn(1, 3, 96, 160)).cuda().half()
        want = net(x)
        n = fvm_conv_bns(net)
        got = net(x)
    assert n > 0
    assert any(type(m).__name__ == "_FvmHGBlock" for m in net.modules())
    torch.testing.assert_close(got.float(), want.float(), rtol=3e-2, atol=3e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [256, 7])  # one strip; several strips (odd row halos)
def test_fvm_server_neck_and_head_keep_the_output(rows: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """`_FvmLKPAN` + `_FvmDBHead` on the server detector: the float16 map of the PyTorch neck and head."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from fastforks.kernels import fvm_conv  # noqa: PLC0415 - CUDA only
    from fastforks.ocr.models.ppocrv5.model import _FvmDBHead, _FvmLKPAN  # noqa: PLC0415

    fvm_conv.load(torch.device("cuda"))
    monkeypatch.setattr(_FvmDBHead, "rows", rows)
    torch.manual_seed(0)
    net = Detector(server=True).eval()
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.2, 0.2)
                m.running_var.uniform_(0.5, 2.0)
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.2, 0.2)
        net = net.cuda().half().to(memory_format=torch.channels_last)
        x = torch.randn(1, 3, 96, 160).cuda().half()
        feats = net.backbone(x)
        want = net.head(net.neck(feats))
        net.neck, net.head = _FvmLKPAN(net.neck), _FvmDBHead(net.head)
        got = net.head(net.neck(feats))
    assert got.shape == want.shape
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
def test_fvm_mobile_neck_and_head_keep_the_output() -> None:
    """`_FvmRSEFPN` (projections folded in, SE scale per image), `_FvmDBHead` without the local refinement, the stem."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from fastforks.kernels import fvm_conv  # noqa: PLC0415 - CUDA only
    from fastforks.ocr.models.ppocrv5.model import _FvmConvBN, _FvmDBHead, _FvmRSEFPN  # noqa: PLC0415

    fvm_conv.load(torch.device("cuda"))
    torch.manual_seed(0)
    net = Detector(server=False).eval()
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.2, 0.2)
                m.running_var.uniform_(0.5, 2.0)
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.2, 0.2)
        net = net.cuda().half().to(memory_format=torch.channels_last)
        x = torch.randn(2, 3, 96, 160).cuda().half()  # two images: two SE scales
        want = net(x)
        bb = net.backbone
        bb.conv1 = _FvmConvBN(bb.conv1)
        net.neck = _FvmRSEFPN(net.neck, bb.layer_list)
        bb.layer_list = torch.nn.ModuleList(torch.nn.Identity() for _ in cast("torch.nn.ModuleList", bb.layer_list))
        net.head = _FvmDBHead(net.head)
        got = net(x)
    assert got.shape == want.shape
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)


def test_fold_head_bn_keeps_the_output() -> None:
    """The DB head's BatchNorms folded into the (transposed) convs before them: the same function (float32)."""
    torch.manual_seed(0)
    net = Detector(server=False).eval()
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.5, 0.5)
                m.running_mean.uniform_(-0.5, 0.5)
                m.running_var.uniform_(0.5, 2)
        x = torch.randn(1, 3, 64, 96)
        want = net(x)
        fold_head_bn(net)
        got = net(x)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) and "conv_bn" in n for n, m in net.named_modules())
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_bench_page_has_text_lines() -> None:
    page = text_page(108, 192)
    assert page.shape == (108, 192, 3)
    assert page.dtype == np.uint8
    assert (page < 128).any(axis=(1, 2)).sum() > 10  # dark rows: several lines of words
    np.testing.assert_array_equal(page, text_page(108, 192))  # fixed seed


def test_local_detector_strips_preserve_halos() -> None:
    head = DBHead(16, local=True).eval()
    rng = torch.Generator().manual_seed(541)
    half_res = torch.randn(2, 4, 131, 9, generator=rng)
    shrink = torch.rand(2, 1, 262, 18, generator=rng)
    with torch.inference_mode():
        full = head.last_1(head.last_3(torch.cat((shrink, up(half_res, 2)), dim=1))).sigmoid()
        strips = head._local_strips(shrink, half_res)
    torch.testing.assert_close(strips, full, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_local_detector_uses_strips_in_every_dtype(dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    head = DBHead(16, local=True).eval().to(dtype)
    x = torch.randn(1, 16, 70, 5, generator=torch.Generator().manual_seed(7)).to(dtype)
    monkeypatch.setattr(heads, "_LOCAL_STRIP_PIXELS", 0)  # 128-row strips at any width
    calls = []
    strips = DBHead._local_strips
    monkeypatch.setattr(DBHead, "_local_strips", lambda self, *a: calls.append(1) or strips(self, *a))
    with torch.inference_mode():
        got = head(x)
        shrink, f = head.binarize(x)
        want = 0.5 * (shrink + head.last_1(head.last_3(torch.cat((shrink, up(f, 2)), dim=1))).sigmoid())
    assert calls == [1]
    torch.testing.assert_close(got, want, rtol=0.0, atol=1e-6)


def _reference_line(mask: np.ndarray, p: tuple[int, int], q: tuple[int, int]) -> None:
    """OpenCV's 8-connected `Line` stepped pixel by pixel (the loop `_db._line` replaces with its closed form)."""
    h, w = mask.shape
    a, b = list(p), list(q)
    if _db._outside(w, h, a, b) and not _db._clip_line(w, h, a, b):
        return
    (x0, y0), (x1, y1) = a, b
    if x1 < x0:
        x0, y0, x1, y1 = x1, y1, x0, y0
    dx, dy = x1 - x0, y1 - y0
    sy = 1 if dy >= 0 else -1
    dy = abs(dy)
    vert = dy > dx
    if vert:
        dx, dy = dy, dx
    err = dx - 2 * dy
    x, y = x0, y0
    for _ in range(dx + 1):
        mask[y, x] = 1
        diag = err < 0
        err += -2 * dy + (2 * dx if diag else 0)
        if vert:
            y += sy
            x += 1 if diag else 0
        else:
            x += 1
            y += sy if diag else 0


def test_line_matches_the_stepped_line() -> None:
    """`_db._line`'s closed form draws OpenCV's stepped line exactly: every direction, long lines, clipped ends."""
    rng = np.random.default_rng(0)
    h, w = 61, 3000
    ends = [((5, 5), (5, 5)), ((0, 0), (2999, 60)), ((2999, 0), (0, 60)), ((10, 60), (11, 0)), ((-40, -7), (3100, 70))]
    ends += [
        tuple(tuple(int(v) for v in rng.integers((-50, -20), (w + 50, h + 20))) for _ in range(2)) for _ in range(400)
    ]
    for _ in range(200):  # a small minor-axis drift (the slice-run path), both axes, both directions
        (x, y), (dx, dy) = rng.integers((-20, -5), (w + 20, h + 5)), rng.integers((-900, -17), (900, 18))
        ends.append(
            ((int(x), int(y)), (int(x + dx), int(y + dy)) if rng.random() < 0.5 else (int(x + dy), int(y + dx)))
        )
    for p, q in ends:
        got, want = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        _db._line(got, p, q)
        _reference_line(want, p, q)
        assert np.array_equal(got, want), (p, q)


@pytest.mark.mlx
def test_mlx_se_in_float16_on_a_large_map() -> None:
    """MLX accumulates a float16 mean in float16: on a large map the squeeze-excitation gate became NaN."""
    mx = pytest.importorskip("mlx.core")
    from fastforks.ocr.models.ppocrv5 import mlx_net  # noqa: PLC0415 - needs mlx
    from fastforks.ocr.models.ppocrv5.net.backbones import _SE  # noqa: PLC0415

    torch.manual_seed(0)
    layer = _SE(8).eval()
    x = torch.full((1, 8, 200, 200), 8.0)  # the float16 sum is 320000, past float16
    with torch.no_grad():
        want = layer(x).permute(0, 2, 3, 1).numpy()
    got = mlx_net._se(layer, mx.float16)(mx.full((1, 200, 200, 8), 8.0, mx.float16))
    np.testing.assert_allclose(np.array(got.astype(mx.float32)), want, rtol=2e-3, atol=2e-3)
