"""`detr_decoder`: every launch against the PyTorch operations it replaces, in float32."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

from fastforks.detection._attention import sample_maps
from fastforks.detection._rtdetr import Mlp, inverse_sigmoid
from fastforks.detection._rtdetr_kernels import full
from fastforks.detection.models.dfine.net import distance2bbox, weighting_function
from fastforks.kernels import detr_decoder as ops

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.gpu
EPS = 1e-5


@pytest.fixture
def randn() -> Callable[..., torch.Tensor]:
    gen = torch.Generator("cuda").manual_seed(1)
    return lambda *shape: torch.randn(*shape, device="cuda", generator=gen)


def _close(got: torch.Tensor, want: torch.Tensor, tol: float = 2e-3) -> None:
    assert got.shape == want.shape
    assert ((got.float() - want).abs() <= tol * (1 + want.abs())).all(), (got.float() - want).abs().max()


@pytest.mark.parametrize("d", [8, 128, 256])
@torch.inference_mode()
def test_layer_norm(d: int, randn: Callable[..., torch.Tensor]) -> None:
    """Plain, with a limited sum behind it, gated from two halves into a slice, with replaced rows, values past fp16."""
    rows, ln = 37, ops.Linear(randn(d), randn(d))
    x, plus, gate = randn(rows, 2 * d).half() * 3, randn(rows, d).half() * 8, randn(rows, 2 * d).half()

    def norm(t: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(t.float(), (d,), *ln, EPS)

    one = x[:, :d].contiguous()
    got, total = ops.layer_norm(one, ln, EPS, plus=plus, limit=10.0)
    _close(got, norm(one))
    _close(total, got.float() + plus.float().clamp(-10, 10), 1e-3)
    wide = torch.zeros(rows, 2 * d, device="cuda", dtype=torch.float16)
    ops.layer_norm(x, ln, EPS, gate=gate, out=wide[:, d:])
    a, b = x.float().chunk(2, 1)
    _close(wide[:, d:], norm(gate[:, :d].float() * a + gate[:, d:].float() * b))
    assert not wide[:, :d].any()
    valid, fill = torch.arange(10, device="cuda") % 3 > 0, randn(d)
    got, _ = ops.layer_norm(one[:30], ln, EPS, valid=valid, fill=fill)
    _close(got, norm(torch.where(valid.repeat(3)[:, None], one[:30].float(), fill)))
    one[0, 0] = torch.inf
    _close(ops.layer_norm(one, ln, EPS)[0], norm(one.float().clamp(-65504, 65504)))


@torch.inference_mode()
def test_add_limited(randn: Callable[..., torch.Tensor]) -> None:
    x, y = randn(5, 24).half(), randn(5, 24).half() * 9
    assert torch.equal(ops.add_limited(x, y, 10.0), x + y.clamp(-10, 10))


@pytest.mark.parametrize("points", [[4, 4, 4], [3, 6, 3], [2, 2, 2, 2], [6, 6], [5]])
@pytest.mark.parametrize("d", [128, 256])
@torch.inference_mode()
def test_deform(points: list[int], d: int, randn: Callable[..., torch.Tensor]) -> None:
    """Batch 2, boxes partly outside: within float16 rounding of the float32 PyTorch path."""
    b, q, heads, n = 2, 37, 8, sum(points)
    maps = [randn(b, 40 >> i, 56 >> i, d).half() for i in range(len(points))]
    ref, y = torch.sigmoid(randn(b, q, 4) * 3), (randn(b * q, 3 * heads * n) * 2).half()
    scale = torch.tensor([1.0 / p for p in points for _ in range(p)], device="cuda")
    offsets = y[:, : 2 * heads * n].float().view(b, q, heads, n, 2)
    weights = y[:, 2 * heads * n :].float().view(b, q, heads, n).softmax(-1)
    loc = ref[:, :, None, None, :2] + offsets * scale[:, None] * ref[:, :, None, None, 2:] * 0.5
    chw = [m.permute(0, 3, 1, 2).reshape(b * heads, d // heads, *m.shape[1:3]).float() for m in maps]
    want = sample_maps(chw, loc, weights, points).flatten(0, 1)
    out = torch.zeros(b * q, 2 * d, device="cuda", dtype=torch.float16)
    ops.deform(y, ref.flatten(0, 1), scale, maps, points, heads, out[:, d:])
    _close(out[:, d:], want)
    assert not out[:, :d].any()


@pytest.mark.parametrize("act", ["relu", "silu"])
@torch.inference_mode()
def test_boxes(act: str, randn: Callable[..., torch.Tensor]) -> None:
    """D-FINE's first layer (new base boxes), a later one with the quality, and a plain box head on box logits."""
    rows, d, scale, silu = 41, 128, 4.0, act == "silu"
    mlps = Mlp(d, d, 4, 1, act), Mlp(4, 2 * d, d, 2, act), Mlp(20, 64, 1, 2, act)
    head, position, lqe = (m.cuda() for m in mlps)
    h, prior = randn(rows, d).half(), torch.sigmoid(randn(rows, 4))
    prior[0] = torch.tensor([0.0, 1.0, 1e-7, 0.5])
    act_fn, first = (F.silu if silu else F.relu), full(position.layers[0])

    def moved(base: torch.Tensor, sums: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prob = sums.unflatten(-1, (4, ops.BINS)).softmax(-1)
        return distance2bbox(base, prob @ project, scale), prob

    project, bins = weighting_function(scale).cuda(), [randn(rows, 136).half() * 3 for _ in range(2)]
    base, sums = torch.empty(rows, 4, device="cuda"), torch.full((rows, 132), torch.nan, device="cuda")
    top = h, full(head.layers[0]), prior
    ref, hidden, quality = ops.boxes(top, base, ops.Dist(bins[0], sums, project, scale), first, silu=silu)
    want_base, want = torch.sigmoid(head(h.float()) + inverse_sigmoid(prior)), bins[0][:, :132].float()
    _close(base, want_base, 1e-5)
    _close(ref, moved(want_base, want)[0], 1e-5)
    assert hidden is not None
    assert quality is None
    _close(hidden, act_fn(position.layers[0](ref)))
    layers = full(lqe.layers[0]), full(lqe.layers[1])
    ref, hidden, quality = ops.boxes(None, base, ops.Dist(bins[1], sums, project, scale), quality=layers, silu=silu)
    want = want + bins[1][:, :132].float()
    _close(sums, want, 1e-6)
    box, prob = moved(want_base, want)
    _close(ref, box, 1e-5)
    best = prob.topk(4, -1).values
    assert hidden is None
    assert quality is not None
    _close(quality, lqe(torch.cat([best, best.mean(-1, keepdim=True)], -1).flatten(1))[:, 0], 1e-5)
    prior[1] = torch.inf
    ref, _, _ = ops.boxes((h, full(head.layers[0]), prior), logits=True)
    _close(ref, torch.sigmoid(head(h.float()) + prior), 1e-5)


def _sample(kind: str, randn: Callable[..., torch.Tensor], *shape: int) -> torch.Tensor:
    x = randn(*shape)
    if kind == "infinite":
        x[x > 2] = torch.inf
        x[x < -2] = -torch.inf
    return {"ties": x.round(), "equal": torch.zeros_like(x), "wide": x**9}.get(kind, x - 5).half()


@pytest.mark.parametrize("kind", ["normal", "ties", "equal", "wide", "infinite"])
@torch.inference_mode()
def test_picks(kind: str, randn: Callable[..., torch.Tensor]) -> None:
    """The top-k as a stable sort of the float32 values, with and without a quality, for few and many values."""
    for b, q, classes, k in ((1, 300, 80, 300), (3, 300, 366, 300), (2, 7, 5, 30), (1, 100, 3, 300)):
        logits = torch.full((b * q, classes + -classes % 8), 9e3, device="cuda", dtype=torch.float16)
        logits[:, :classes] = _sample(kind, randn, b * q, classes)
        boxes = torch.rand(b * q, 4, device="cuda")
        for quality in (None, randn(b * q)):
            values = logits[:, :classes].float() + (0 if quality is None else quality[:, None])
            best, at = values.view(b, -1).sort(stable=True, dim=1, descending=True)
            scores, labels, got = ops.pick_boxes(logits, quality, boxes, classes, k, b)
            torch.testing.assert_close(scores, best[:, :k].sigmoid(), rtol=0, atol=1e-6)
            assert torch.equal(labels, at[:, :k] % classes)
            cx, cy, w, h = boxes.view(b, q, 4)[torch.arange(b).view(b, 1), at[:, :k] // classes].unbind(-1)
            want = torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), -1)
            torch.testing.assert_close(got, want, rtol=0, atol=1e-6)
    for b, n, k in ((1, 8400, 300), (2, 2101, 300), (3, 333, 300), (1, 21, 21)):
        table = _sample(kind, randn, b * n, 80)
        scores, rows, anchors = ops.best(table, 77), randn(b * n, 128).half(), randn(n, 4)
        assert torch.equal(scores, table[:, :77].amax(1))
        at = scores.view(b, n).sort(stable=True, dim=1, descending=True).indices[:, :k]
        got, prior = ops.pick_rows(scores, rows, anchors, k, b)
        assert torch.equal(got, rows.view(b, n, 128)[torch.arange(b).view(b, 1), at].flatten(0, 1))
        assert torch.equal(prior, anchors[at].flatten(0, 1))


@torch.inference_mode()
def test_unsupported_tensors_are_refused(randn: Callable[..., torch.Tensor]) -> None:
    x = randn(4, 12).half()
    with pytest.raises(ValueError, match="detr_decoder"):
        ops.layer_norm(x, ops.Linear(randn(12), randn(12)), EPS)
    with pytest.raises(ValueError, match="detr_decoder"):
        ops.pick_boxes(randn(300, 80), None, randn(300, 4), 80, 300, 1)
    with pytest.raises(ValueError, match="detr_decoder"):
        ops.boxes(None)
